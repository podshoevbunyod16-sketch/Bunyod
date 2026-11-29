"""HF Hub API client. External model repositories are untrusted data, never code."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASE = 'https://huggingface.co'
_REPO = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$')
_SHA = re.compile(r'^[0-9a-fA-F]{40}$')


class HuggingFaceError(RuntimeError):
    pass


def _repo(repo_id: str) -> str:
    if not _REPO.fullmatch(repo_id) or any(p in ('.', '..') or p.endswith('.') for p in repo_id.split('/')):
        raise ValueError('Invalid Hugging Face repository id')
    return repo_id


def _file_path(name: str) -> str:
    # Disallow Windows paths, dot segments, special names, and symlinks via fresh staging.
    if not isinstance(name, str) or not name or '\\' in name or '\x00' in name or ':' in name:
        raise HuggingFaceError('Unsafe repository file path')
    parts = name.split('/')
    if any(not p or p in ('.', '..') or p.endswith(('.', ' ')) for p in parts):
        raise HuggingFaceError('Unsafe repository file path')
    if any(p.upper().split('.')[0] in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))} for p in parts):
        raise HuggingFaceError('Unsafe repository file path')
    return str(PurePosixPath(name))


class _SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = (target.hostname or '').lower()
        if target.scheme != 'https' or not (host == 'huggingface.co' or host.endswith('.huggingface.co') or host == 'hf.co' or host.endswith('.hf.co')):
            raise HuggingFaceError('Blocked redirect outside Hugging Face HTTPS hosts')
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and host != 'huggingface.co':
            result.remove_header('Authorization')
        return result


class HuggingFaceCatalog:
    def __init__(self, secrets, home_dir: Path, offline_getter=lambda: False, opener=None):
        self._secrets = secrets
        self._home = Path(home_dir)
        self._offline = offline_getter
        self._opener = opener or build_opener(_SafeRedirect())

    def _open(self, path, *, params=None):
        if self._offline():
            raise HuggingFaceError('Offline mode: Hugging Face requests are disabled')
        url = BASE + path + (('?' + urlencode(params, doseq=True)) if params else '')
        token = self._secrets.get_secret('huggingface_token')
        headers = {'User-Agent': 'ModelForge-HF-Catalog/1.0'}
        if token:
            headers['Authorization'] = 'Bearer ' + token
        for attempt in range(3):
            try:
                return self._opener.open(Request(url, headers=headers), timeout=15)
            except HTTPError as exc:
                code = exc.code
                if (code == 429 or 500 <= code < 600) and attempt < 2:
                    time.sleep(0.25 * (2 ** attempt))
                    continue
                raise HuggingFaceError(f'Hugging Face returned HTTP {code}; check access, rate limits, or retry later') from None
            except (URLError, OSError, TimeoutError):
                if attempt < 2:
                    time.sleep(0.25 * (2 ** attempt))
                    continue
                raise HuggingFaceError('Hugging Face network request failed or timed out') from None
        raise HuggingFaceError('Hugging Face request failed')

    def _json(self, path, params=None):
        try:
            with self._open(path, params=params) as response:
                data = response.read(8 * 1024 * 1024 + 1)
            if len(data) > 8 * 1024 * 1024:
                raise HuggingFaceError('Hugging Face metadata response is too large')
            return json.loads(data)
        except (ValueError, UnicodeError):
            raise HuggingFaceError('Invalid Hugging Face metadata response') from None
        except (OSError, URLError, TimeoutError):
            raise HuggingFaceError('Hugging Face response failed or timed out') from None

    def search(self, query='', languages=(), tags=(), limit=10):
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError('limit must be between 1 and 100')
        filters = [f'language:{v}' for v in languages if v] + [v for v in tags if v]
        data = self._json('/api/models', {'search': query, 'filter': filters, 'limit': limit})
        if not isinstance(data, list):
            raise HuggingFaceError('Unexpected Hugging Face search response')
        return [self.info(item['id']) for item in data if isinstance(item, dict) and isinstance(item.get('id'), str)]

    def info(self, repo_id):
        repo_id = _repo(repo_id)
        data = self._json('/api/models/' + quote(repo_id, safe='/'), {'blobs': 'true'})
        if not isinstance(data, dict):
            raise HuggingFaceError('Unexpected Hugging Face model response')
        files = []
        for f in data.get('siblings') or []:
            if not isinstance(f, dict) or not isinstance(f.get('rfilename'), str):
                raise HuggingFaceError('Invalid Hugging Face file metadata')
            size = f.get('size')
            if size is None and isinstance(f.get('lfs'), dict):
                size = f['lfs'].get('size')
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                size = None
            files.append({'path': f['rfilename'], 'size_bytes': size})
        sizes_known = bool(files) and all(f['size_bytes'] is not None for f in files)
        tags = data.get('tags') if isinstance(data.get('tags'), list) else []
        card = data.get('cardData') if isinstance(data.get('cardData'), dict) else {}
        license_value = card.get('license') or next((x[8:] for x in tags if isinstance(x, str) and x.startswith('license:')), None)
        if not isinstance(license_value, str) or not license_value.strip() or license_value.strip().lower() in ('other', 'unknown', 'none', 'unspecified'):
            license_value = None
        return {'repo_id': repo_id, 'name': data.get('modelId') or data.get('id') or repo_id,
                'author': data.get('author'), 'license': license_value,
                'license_display': license_value or 'license not specified', 'tags': tags,
                'task': data.get('pipeline_tag'), 'revision': data.get('sha'), 'files': files,
                'total_size_bytes': sum(f['size_bytes'] for f in files) if sizes_known else None,
                'parameters': (data.get('safetensors') or {}).get('total') if isinstance(data.get('safetensors'), dict) else None,
                'source': 'Hugging Face API', 'trust_remote_code': False}

    def search_datasets(self, query, limit=10):
        """Discover dataset cards only; no automatic download or rights inference."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError('A dataset search topic is required')
        if type(limit) is not int or not 1 <= limit <= 30:
            raise ValueError('limit must be between 1 and 30')
        data = self._json('/api/datasets', {'search': query, 'limit': limit})
        if not isinstance(data, list):
            raise HuggingFaceError('Unexpected Hugging Face dataset search response')
        results = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get('id'), str):
                continue
            repo_id = _repo(item['id'])
            card = self._json('/api/datasets/' + quote(repo_id, safe='/'))
            if not isinstance(card, dict):
                raise HuggingFaceError('Unexpected Hugging Face dataset metadata')
            card_data = card.get('cardData') if isinstance(card.get('cardData'), dict) else {}
            tags = card.get('tags') if isinstance(card.get('tags'), list) else []
            license_value = card_data.get('license') or next((tag[8:] for tag in tags if isinstance(tag, str) and tag.startswith('license:')), None)
            if not isinstance(license_value, str) or not license_value.strip() or license_value.strip().lower() in ('other', 'unknown', 'none', 'unspecified'):
                license_value = None
            results.append({'repo_id': repo_id, 'revision': card.get('sha'), 'license': license_value,
                            'license_display': license_value or 'license not specified',
                            'gated': card.get('gated'), 'private': card.get('private'),
                            'source': 'Hugging Face dataset API', 'url': BASE + '/datasets/' + quote(repo_id, safe='/')})
        return results

    def download(self, repo_id, *, confirmed=False, confirm_missing_license=False, max_bytes=None):
        if confirmed is not True:
            raise HuggingFaceError('Explicit download confirmation is required')
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError('A positive max_bytes download limit is required')
        repo_id = _repo(repo_id)
        info = self.info(repo_id)
        if not info['license'] and confirm_missing_license is not True:
            raise HuggingFaceError('License not specified; separate confirmation is required')
        total, revision, files = info['total_size_bytes'], info['revision'], info['files']
        if total is None:
            raise HuggingFaceError('File sizes are incomplete; download refused')
        if total > max_bytes:
            raise HuggingFaceError('Repository exceeds the specified download limit')
        if not isinstance(revision, str) or not _SHA.fullmatch(revision):
            raise HuggingFaceError('Immutable repository revision unavailable; download refused')
        names = [_file_path(f['path']) for f in files]
        folded = [name.casefold() for name in names]
        folded_names = set(folded)
        if len(folded_names) != len(names) or any('/'.join(name.split('/')[:i]).casefold() in folded_names for name in names for i in range(1, len(name.split('/')))):
            raise HuggingFaceError('Conflicting repository paths')
        root = self._home / 'hf_downloads'
        root.mkdir(parents=True, exist_ok=True)
        if total > shutil.disk_usage(root).free:
            raise HuggingFaceError('Insufficient free disk space')
        destination = root / (repo_id.replace('/', '--') + '--' + revision)
        if destination.exists():
            raise HuggingFaceError('Destination already exists; refusing to overwrite')
        transferred = 0
        with tempfile.TemporaryDirectory(prefix='.hf-', dir=root) as staging:
            for item, name in zip(files, names):
                target = Path(staging).joinpath(*name.split('/'))
                target.parent.mkdir(parents=True, exist_ok=True)
                url = '/' + quote(repo_id, safe='/') + '/resolve/' + revision + '/' + quote(name, safe='/')
                count = 0
                try:
                    with self._open(url) as response, target.open('xb') as output:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            count += len(chunk)
                            transferred += len(chunk)
                            if count > item['size_bytes'] or transferred > max_bytes:
                                raise HuggingFaceError('Download exceeded declared size or configured limit')
                            output.write(chunk)
                except (OSError, URLError, TimeoutError):
                    raise HuggingFaceError('Download failed while reading or writing; partial files were removed') from None
                if count != item['size_bytes']:
                    raise HuggingFaceError('Downloaded size differs from Hugging Face metadata')
            os.rename(staging, destination)
        return {'repo_id': repo_id, 'revision': revision, 'license': info['license_display'], 'bytes': transferred,
                'path': str(destination), 'download_name': destination.name, 'trust_remote_code': False, 'executed': False}
