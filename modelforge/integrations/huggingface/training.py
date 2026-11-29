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
             learning_rate: float = 0.00005, seed: int = 42, cancel_event=None) -> dict:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError('HF training cancelled before start')
    if license_confirmed is not True:
        raise HFFinetuneError('Confirm that the model license permits this use before fine-tuning')
    if importlib.util.find_spec('torch') is None or importlib.util.find_spec('transformers') is None:
        raise HFFinetuneError('PyTorch/Transformers unavailable; install modelforge-ai[hf-training]')
    if getattr(sys, 'frozen', False):
        raise HFFinetuneError('Isolated HF training is unavailable in frozen builds')
    if not isinstance(download_name, str) or Path(download_name).name != download_name or download_name in ('', '.', '..') or '\\' in download_name:
        raise HFFinetuneError('Select a model folder inside hf_downloads')
    root = (core.home_dir / 'hf_downloads').resolve()
    model_dir = (root / download_name).resolve()
    if model_dir.parent != root or not model_dir.is_dir():
        raise HFFinetuneError('Model directory not found inside hf_downloads')
    for name in ('model.safetensors','config.json','tokenizer.json'):
        file = model_dir / name
        if not file.is_file() or file.is_symlink() or file.resolve().parent != model_dir:
            raise HFFinetuneError('A single model.safetensors, config.json and tokenizer.json are required')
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
        with safe_open(model_dir / 'model.safetensors', framework='np') as tensors:
            parameters = sum(math.prod(tensors.get_slice(k).get_shape()) for k in tensors.keys())
    except Exception:
        raise HFFinetuneError('Invalid or unsupported safetensors file') from None
    if not parameters or 16 * parameters >= budget:
        raise HFFinetuneError('Estimated parameter memory exceeds device budget or model is empty')
    meta = core.datasets.get_dataset(dataset_id)
    splits = core.datasets.load_splits(dataset_id)  # Verify saved provenance when present.
    core.datasets.validate_training_splits(splits)
    split_path = Path(meta['stored_path']).parent / 'splits.json'
    split_sha = _sha(split_path)
    model_sha = _sha(model_dir / 'model.safetensors')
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
           'model_sha256':model_sha, 'code_version':code}
    snapshot = run / 'splits.json'
    snapshot.write_bytes(split_path.read_bytes())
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
    started = time.monotonic()
    with (run / 'worker.log').open('w+', encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, '-m', 'modelforge.integrations.huggingface.training_worker', str(config_path)], stdout=log, stderr=log, env=env)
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
