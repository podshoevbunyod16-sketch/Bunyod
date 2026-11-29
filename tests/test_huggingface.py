"""Offline synthetic mocks; no values here are recorded or real HF metadata."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

import pytest
from fastapi.testclient import TestClient

from modelforge.core.runtime import ModelForgeCore
from modelforge.backend.api import create_app
from modelforge.integrations.huggingface import HuggingFaceCatalog, HuggingFaceError
from modelforge.integrations.huggingface.catalog import _SafeRedirect
from modelforge.registry.fit import assess_models, CapabilitiesRequired
from modelforge.security.secrets import SecretManager

MOCK = json.loads((Path(__file__).parent / 'fixtures/huggingface/synthetic_responses.json').read_text())

class Response(io.BytesIO):
    pass

class MockOpener:
    def __init__(self, data=None):
        self.data = data or MOCK
        self.requests = []
    def open(self, req, timeout):
        self.requests.append(req)
        if '/resolve/' in req.full_url:
            return Response(b'abcd' if req.full_url.endswith('weights.safetensors') else b'{}')
        obj = self.data['search'] if req.full_url.split('?')[0].endswith('/api/models') else self.data['model']
        return Response(json.dumps(obj).encode())

def client(tmp_path, data=None):
    opener = MockOpener(data)
    return HuggingFaceCatalog(SecretManager(tmp_path), tmp_path, opener=opener), opener

def fake_report(budget=1000):
    # Synthetic measurements for unit tests only.
    return {'status':'completed', 'memory_budget':{'bytes':budget}, 'benchmark':{'reference_step':{'status':'ok','weights_changed':True,'peak_rss_bytes':100}}}


def test_search_card_offline_mock_and_filters(tmp_path):
    catalog, op = client(tmp_path)
    result = catalog.search('example', ['ru'], ['text-generation'], 1)
    assert result[0]['author'] == 'example-author' and result[0]['license'] == 'mit'
    assert result[0]['total_size_bytes'] == 6 and result[0]['task'] == 'text-generation'
    assert 'language%3Aru' in op.requests[0].full_url and 'text-generation' in op.requests[0].full_url
    assert result[0]['trust_remote_code'] is False


def test_fit_mock_capabilities_estimates_and_hidden():
    result = assess_models([{'repo_id':'mock/small','parameters':100}, {'repo_id':'mock/large','parameters':500}, {'repo_id':'mock/unknown'}], fake_report())
    assert result['recommendations'][0]['fits_inference'] is True
    assert result['recommendations'][0]['fits_finetune'] is None
    assert result['recommendations'][0]['inference_memory_estimate_bytes'] == 500
    assert result['hidden_count'] == 2 and result['hidden'][0]['fits_inference'] is False
    assert 'exceeds' in result['hidden'][0]['reason'] and result['hidden'][1]['fits_inference'] is None
    with pytest.raises(CapabilitiesRequired):
        assess_models([], {})


def test_no_confirmation_or_unknown_license_no_file_request(tmp_path):
    data = json.loads(json.dumps(MOCK)); data['model']['tags'] = []; data['model']['cardData'] = {}
    catalog, op = client(tmp_path, data)
    with pytest.raises(HuggingFaceError, match='confirmation'):
        catalog.download('example-author/example-model', max_bytes=100)
    assert not op.requests
    with pytest.raises(HuggingFaceError, match='License not specified'):
        catalog.download('example-author/example-model', confirmed=True, max_bytes=100)
    assert len(op.requests) == 1 and not (tmp_path / 'hf_downloads').exists()
    with pytest.raises(HuggingFaceError, match='exceeds'):
        catalog.download('example-author/example-model', confirmed=True, confirm_missing_license=True, max_bytes=5)
    assert not (tmp_path / 'hf_downloads').exists()


def test_explicit_download_with_quota_and_no_execution(tmp_path):
    catalog, op = client(tmp_path)
    result = catalog.download('example-author/example-model', confirmed=True, max_bytes=6)
    assert result['bytes'] == 6 and not result['trust_remote_code'] and not result['executed']
    assert (Path(result['path']) / 'weights.safetensors').read_bytes() == b'abcd'
    assert len(op.requests) == 3


def test_download_blocks_size_mismatch_and_path_traversal(tmp_path):
    data = json.loads(json.dumps(MOCK)); data['model']['siblings'][0]['size'] = 2
    catalog, op = client(tmp_path, data)
    with pytest.raises(HuggingFaceError, match='exceeded'):
        catalog.download('example-author/example-model', confirmed=True, max_bytes=10)
    assert not list((tmp_path / 'hf_downloads').iterdir())
    data['model']['siblings'][0]['rfilename'] = '../bad'
    with pytest.raises(HuggingFaceError, match='Unsafe'):
        catalog.download('example-author/example-model', confirmed=True, max_bytes=10)


def test_credentials_not_logged_and_rate_limit_retry(tmp_path, caplog, monkeypatch):
    manager = SecretManager(tmp_path)
    token = 'hf_mock_secret_for_testing_only'
    manager.set_secret('huggingface_token', token)
    class Fails:
        def __init__(self): self.calls = 0
        def open(self, req, timeout):
            self.calls += 1
            assert req.get_header('Authorization') == 'Bearer ' + token
            raise HTTPError(req.full_url, 429, token, {}, None)
    opener = Fails()
    catalog = HuggingFaceCatalog(manager, tmp_path, opener=opener)
    monkeypatch.setattr('modelforge.integrations.huggingface.catalog.time.sleep', lambda _: None)
    with caplog.at_level(logging.DEBUG), pytest.raises(HuggingFaceError) as exc:
        catalog.info('example-author/example-model')
    assert opener.calls == 3 and token not in str(exc.value) and token not in caplog.text


def test_redirect_is_https_restricted_and_removes_auth():
    handler = _SafeRedirect()
    req = Request('https://huggingface.co/model', headers={'Authorization': 'Bearer testsecret'})
    result = handler.redirect_request(req, None, 302, 'Found', {}, 'https://cas-bridge.xethub.hf.co/file')
    assert not result.has_header('Authorization')
    with pytest.raises(HuggingFaceError):
        handler.redirect_request(req, None, 302, 'Found', {}, 'https://evil.example/file')


def test_api_requires_confirmation_before_any_request(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    def no_network(*args, **kwargs):
        raise AssertionError('Network must not run')
    monkeypatch.setattr(core.huggingface, 'download', no_network)
    try:
        with TestClient(create_app(core=core)) as c:
            assert c.post('/api/v1/hf/download/a/b', json={'confirmed':False,'max_bytes':100}).status_code == 400
            assert c.post('/api/v1/hf/download/a/b', headers={'origin':'https://evil.example'}, json={'confirmed':True,'max_bytes':100}).status_code == 403
            assert c.get('/api/v1/hf/fit/a/b').status_code == 409
    finally:
        core.shutdown()


def test_unknown_license_other_is_not_explicit(tmp_path):
    data = json.loads(json.dumps(MOCK))
    data['model']['tags'] = ['license:other']
    data['model']['cardData'] = {'license':'other'}
    catalog, _ = client(tmp_path, data)
    assert catalog.info('example-author/example-model')['license'] is None
    with pytest.raises(HuggingFaceError, match='License not specified'):
        catalog.download('example-author/example-model', confirmed=True, max_bytes=10)


def test_api_search_and_info_use_mocked_hf(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    report = fake_report()
    (tmp_path / 'capabilities.json').write_text(json.dumps(report))
    monkeypatch.setattr(core.huggingface, 'search', lambda *args: [{'repo_id':'mock/model', 'parameters':100}])
    monkeypatch.setattr(core.huggingface, 'info', lambda repo: {'repo_id':repo, 'parameters':100})
    try:
        with TestClient(create_app(core=core)) as c:
            assert c.get('/api/v1/hf/search?q=mock&language=ru').json()['recommendations'][0]['fits_inference'] is True
            assert c.get('/api/v1/hf/models/mock/model').json()['repo_id'] == 'mock/model'
            assert c.get('/api/v1/hf/fit/mock/model').json()['recommendations'][0]['fits_finetune'] is None
    finally:
        core.shutdown()


def test_offline_mode_refuses_network(tmp_path):
    opener = MockOpener()
    catalog = HuggingFaceCatalog(SecretManager(tmp_path), tmp_path, offline_getter=lambda: True, opener=opener)
    with pytest.raises(HuggingFaceError, match='Offline mode'):
        catalog.info('example-author/example-model')
    assert not opener.requests


def test_incomplete_metadata_fails_closed(tmp_path):
    data = json.loads(json.dumps(MOCK)); data['model']['siblings'][0].pop('size')
    catalog, op = client(tmp_path, data)
    assert catalog.info('example-author/example-model')['total_size_bytes'] is None
    with pytest.raises(HuggingFaceError, match='sizes are incomplete'):
        catalog.download('example-author/example-model', confirmed=True, max_bytes=100)
    assert all('/resolve/' not in r.full_url for r in op.requests)
