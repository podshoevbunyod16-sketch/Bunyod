"""Bounded offline fine-tuning of a narrow, locally downloaded HF model subset."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from modelforge.platforms.capabilities import device_info, memory_budget


class HFFinetuneError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def finetune(core, download_name: str, dataset_id: str, *, license_confirmed: bool,
             max_seconds: float, epochs: int = 1, context_length: int = 64,
             learning_rate: float = 0.00005, seed: int = 42, cancel_event=None,
             method: str = "full", lora_rank: int = 4, backend: str = "peft") -> dict:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError('HF training cancelled before start')
    if license_confirmed is not True:
        raise HFFinetuneError('Confirm that the model license permits this use before fine-tuning')
    if backend not in ('peft', 'unsloth'):
        raise ValueError('Unsupported HF training backend')
    if backend == 'peft' and (importlib.util.find_spec('torch') is None or importlib.util.find_spec('transformers') is None):
        raise HFFinetuneError('PyTorch/Transformers unavailable; install modelforge-ai[hf-training]')
    if backend == 'unsloth' and method != 'lora':
        raise ValueError('Unsloth currently supports only LoRA in ModelForge')
    if method not in ('full', 'lora'):
        raise ValueError('Supported training methods: full, lora')
    if isinstance(lora_rank, bool) or not isinstance(lora_rank, int) or not 1 <= lora_rank <= 64:
        raise ValueError('lora_rank must be an integer between 1 and 64')
    if backend == 'peft' and method == 'lora' and (importlib.util.find_spec('peft') is None or importlib.util.find_spec('accelerate') is None):
        raise HFFinetuneError('LoRA dependencies unavailable; install modelforge-ai[hf-lora]')
    if backend == 'unsloth':
        from modelforge.integrations.huggingface.unsloth_status import python_path
        worker_python = python_path(core.home_dir)
        if not worker_python.is_file():
            raise HFFinetuneError('Unsloth runtime not found; set up the isolated runtime first')
    else:
        worker_python = Path(sys.executable)
    if getattr(sys, 'frozen', False):
        raise HFFinetuneError('Isolated HF training is unavailable in frozen builds')
    if not isinstance(download_name, str) or Path(download_name).name != download_name or download_name in ('', '.', '..') or '\\' in download_name:
        raise HFFinetuneError('Select a model folder inside hf_downloads')
    root = (core.home_dir / 'hf_downloads').resolve()
    model_dir = (root / download_name).resolve()
    if model_dir.parent != root or not model_dir.is_dir():
        raise HFFinetuneError('Model directory not found inside hf_downloads')
    for name in ('config.json', 'tokenizer.json'):
        file = model_dir / name
        if not file.is_file() or file.is_symlink() or file.resolve().parent != model_dir:
            raise HFFinetuneError('Local config.json and tokenizer.json are required')
    weight_map = None
    single = model_dir / 'model.safetensors'
    index = model_dir / 'model.safetensors.index.json'
    if single.exists():
        weight_files = [single]
    elif index.is_file() and not index.is_symlink() and index.stat().st_size <= 5 * 1024 * 1024:
        try:
            index_data = json.loads(index.read_text(encoding='utf-8'))
            weight_map = index_data['weight_map']
            if not isinstance(weight_map, dict) or not weight_map or not all(isinstance(k, str) and k and isinstance(v, str) for k, v in weight_map.items()):
                raise ValueError('Invalid index')
            names = set(weight_map.values())
            if len(names) > 512 or any(Path(n).name != n or '/' in n or '\\' in n or ':' in n or '\x00' in n or not n.endswith('.safetensors') for n in names):
                raise ValueError('Unsafe shard path')
            weight_files = [model_dir / n for n in sorted(names)]
        except (OSError, ValueError, KeyError, TypeError):
            raise HFFinetuneError('Invalid or unsafe safetensors shard index') from None
    else:
        raise HFFinetuneError('A model.safetensors or safetensors shard index is required')
    if any(not p.is_file() or p.is_symlink() or p.resolve().parent != model_dir for p in weight_files):
        raise HFFinetuneError('Missing or unsafe safetensors weight file')
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= 86400:
        raise ValueError('max_seconds must be positive and no more than one day')
    if isinstance(epochs, bool) or not isinstance(epochs,int) or not 1 <= epochs <= 100:
        raise ValueError('epochs must be between 1 and 100')
    if isinstance(context_length,bool) or not isinstance(context_length,int) or not 2 <= context_length <= 4096:
        raise ValueError('context_length must be between 2 and 4096')
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer between 0 and 2**32-1')
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1:
        raise ValueError('Invalid learning rate')
    device = device_info(core.home_dir)
    available = device['memory']['available_for_budget_bytes']
    if available is None:
        raise HFFinetuneError('Safe device memory budget is unavailable; no HF training started')
    budget = memory_budget(available, 0.35)
    # A lower-bound screening estimate, never a guarantee of safe peak memory.
    from safetensors import safe_open
    try:
        parameters = 0
        seen = set()
        for weight_file in weight_files:
            with safe_open(weight_file, framework='np') as tensors:
                for key in tensors.keys():
                    if key in seen or (weight_map is not None and weight_map.get(key) != weight_file.name):
                        raise ValueError('Invalid shard index')
                    seen.add(key)
                    parameters += math.prod(tensors.get_slice(key).get_shape())
        if weight_map is not None and seen != set(weight_map):
            raise ValueError('Incomplete shard index')
    except Exception:
        raise HFFinetuneError('Invalid or unsupported safetensors file') from None
    if not parameters or 16 * parameters >= budget:
        raise HFFinetuneError('Estimated parameter memory exceeds device budget or model is empty')
    meta = core.datasets.get_dataset(dataset_id)
    splits = core.datasets.load_splits(dataset_id)  # Verify saved provenance when present.
    core.datasets.validate_training_splits(splits)
    split_path = Path(meta['stored_path']).parent / 'splits.json'
    # Snapshot exactly the verified split, closing the read-after-verification race.
    split_bytes = split_path.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    expected_split = (meta.get('provenance') or {}).get('split_sha256')
    if (expected_split and split_sha != expected_split) or json.loads(split_bytes) != splits:
        raise HFFinetuneError('Dataset split changed during snapshot; training was not started')
    model_files_sha = {p.name: _sha(p) for p in weight_files}
    if weight_map is None:
        model_sha = model_files_sha[weight_files[0].name]
    else:
        model_sha = hashlib.sha256(json.dumps(model_files_sha, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    runs = core.home_dir / 'hf_runs'
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='run-', dir=runs))
    output = run / 'model'
    try:
        code = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=core.repo_root, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        code = 'unknown'
    cfg = {'model_path':str(model_dir), 'splits_path':str(split_path), 'run_path':str(run),
           'output_path':str(output), 'seed':seed, 'learning_rate':learning_rate, 'context_length':context_length,
           'epochs':epochs, 'dataset_sha256':meta['sha256'], 'split_sha256':split_sha,
           'model_sha256':model_sha, 'model_files_sha256':model_files_sha,
           'weight_index_sha256': _sha(index) if weight_map is not None else None,
           'code_version':code, 'method':method, 'lora_rank':lora_rank, 'backend':backend}
    snapshot = run / 'splits.json'
    snapshot.write_bytes(split_bytes)
    if _sha(snapshot) != split_sha:
        raise HFFinetuneError('Dataset split changed during snapshot; training was not started')
    cfg['splits_path'] = str(snapshot)
    cfg['source_hashes'] = {name: _sha(Path(__file__).parent / name) for name in ('training.py', 'training_worker.py')}
    cfg['model_config_sha256'] = _sha(model_dir / 'config.json')
    cfg['tokenizer_sha256'] = _sha(model_dir / 'tokenizer.json')
    config_path = run / 'config.json'
    config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    env = {k: os.environ[k] for k in ('PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP') if k in os.environ}
    env.update({'HOME':str(run), 'USERPROFILE':str(run), 'PYTHONNOUSERSITE':'1', 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1', 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'})
    if backend == 'unsloth':
        env.update({'UNSLOTH_FORCE_CPU':'1', 'CUDA_VISIBLE_DEVICES':''})
    started = time.monotonic()
    with (run / 'worker.log').open('w+', encoding='utf-8') as log:
        process = subprocess.Popen([str(worker_python), str(Path(__file__).parent / 'training_worker.py'), str(config_path)] if backend == 'unsloth' else [sys.executable, '-m', 'modelforge.integrations.huggingface.training_worker', str(config_path)], stdout=log, stderr=log, env=env)
        monitor = psutil.Process(process.pid)
        peak = 0
        reason = None
        while process.poll() is None:
            try:
                peak = max(peak, monitor.memory_info().rss)
            except psutil.Error:
                pass
            if cancel_event is not None and cancel_event.is_set():
                reason = 'cancelled by user'
            elif peak > budget:
                reason = 'memory budget exceeded'
            elif time.monotonic() - started > max_seconds:
                reason = 'time budget exceeded'
            if reason:
                process.kill()
                break
            time.sleep(0.01)
        process.wait()
        if reason or process.returncode != 0:
            import shutil
            shutil.rmtree(output, ignore_errors=True)
            # Do not expose raw third-party exceptions or tokens; logs are redacted.
            log.seek(0)
            detail = core.secrets.redact(log.read()[-4000:])
            log.seek(0); log.truncate(); log.write(detail); log.flush()
            result = {'status':'stopped', 'reason':reason or 'worker failed; see redacted worker.log',
                      'exit_code':process.returncode, 'sampled_peak_rss_bytes':peak, 'run_path':str(run),
                      'memory_budget_bytes':budget, 'elapsed_seconds':time.monotonic()-started}
            (run / 'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
            return result
    result = json.loads((run / 'result.json').read_text(encoding='utf-8'))
    result.update({'run_path':str(run), 'output_path':str(output), 'sampled_peak_rss_bytes':peak,
                   'memory_budget_bytes':budget, 'memory_estimate_bytes':16*parameters,
                   'memory_estimate_note':'16 bytes/parameter, excludes activations and runtime; not a safe upper bound'})
    (run / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return result
