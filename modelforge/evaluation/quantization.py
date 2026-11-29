"""Fixed-validation comparison of a ModelForge FP32 checkpoint and INT8 artifact."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from modelforge.inference.int8 import _file_sha, load_int8
from modelforge.tokenizers.tokenizer import load_tokenizer
from modelforge.training.checkpoints import load_checkpoint, weights_sha256
from modelforge.training.engine import _build_token_windows


def compare_int8(core, model_id: str, dataset_id: str) -> Dict[str, Any]:
    """Measure on validation only; reject mismatched source, tokenizer, or split."""
    info = core.models.get_model(model_id)
    ds = core.datasets.get_dataset(dataset_id)
    splits = core.datasets.load_splits(dataset_id)
    core.datasets.validate_training_splits(splits)
    split_file = Path(ds['stored_path']).parent / 'splits.json'
    split_bytes = split_file.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    provenance = ds.get('provenance')
    if json.loads(split_bytes) != splits or (provenance and provenance.get('split_sha256') != split_sha):
        raise ValueError('Dataset split changed during evaluation snapshot')
    original = load_checkpoint(info['latest_checkpoint'])
    original_sha = weights_sha256(original['weights'])
    artifact = core.artifacts.exports_dir / info['id'] / f"{info['id']}-int8.safetensors"
    with artifact.open('rb') as f:
        artifact_hash = _file_sha(f)
    restored = load_int8(artifact)
    with artifact.open('rb') as f:
        if _file_sha(f) != artifact_hash:
            raise ValueError('INT8 artifact changed during evaluation')
    metadata = restored['metadata']
    tok_path = Path(original['tokenizer_path'] or info['tokenizer_path'])
    tokenizer_bytes = tok_path.read_bytes()
    tok_hash = hashlib.sha256(tokenizer_bytes).hexdigest()
    if (metadata.get('source_model_id') != model_id or metadata.get('source_weights_sha256') != original_sha or
        metadata.get('tokenizer_sha256') != tok_hash or restored['spec'] != info['spec']):
        raise ValueError('INT8 artifact does not match the current checkpoint and tokenizer; export again')
    tokenizer = load_tokenizer(tok_path)
    if hashlib.sha256(tok_path.read_bytes()).hexdigest() != tok_hash:
        raise ValueError('Tokenizer changed during evaluation')
    seq_len = min(64, original['model'].context_length)
    xs, ys = _build_token_windows(splits['val'], tokenizer, seq_len=seq_len)
    mask = ys != 0
    total = int(mask.sum())
    if not total:
        raise ValueError('Validation has no evaluable tokens')
    def measure(model):
        logits = model.forward(xs, training=False).data
        loss = float(model.compute_loss(xs, ys, training=False).data)
        if not math.isfinite(loss) or not np.isfinite(logits).all():
            raise ValueError('Non-finite evaluation result')
        return {'loss': loss, 'next_token_accuracy': float(np.sum((np.argmax(logits, axis=-1) == ys) & mask) / total)}
    before, after = measure(original['model']), measure(restored['model'])
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=core.repo_root, capture_output=True,
                                text=True, timeout=5, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'modelforge'], cwd=core.repo_root,
                                    capture_output=True, text=True, timeout=5, check=True).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = 'unknown', None
    source_hash = hashlib.sha256()
    for file in sorted((core.repo_root / 'modelforge').rglob('*.py')):
        name = file.relative_to(core.repo_root).as_posix().encode()
        source_hash.update(len(name).to_bytes(8, 'little'))
        source_hash.update(name)
        source_hash.update(hashlib.sha256(file.read_bytes()).digest())
    report = {
        'format': 'modelforge-int8-validation-v1', 'created_at_unix': time.time(),
        'model_id': model_id, 'dataset_id': dataset_id, 'dataset_sha256': ds['sha256'],
        'split_sha256': split_sha, 'split': 'val', 'source_weights_sha256': original_sha,
        'artifact_sha256': artifact_hash, 'tokenizer_sha256': tok_hash,
        'windows': int(xs.shape[0]), 'evaluated_tokens': total, 'seq_len': seq_len,
        'seed': None, 'evaluation': 'deterministic, training=False',
        'windowing': 'existing _build_token_windows: overlapping windows and deterministic repetition for short inputs',
        'baseline': before, 'int8_restored_fp32': after,
        'loss_delta': after['loss'] - before['loss'],
        'accuracy_delta': after['next_token_accuracy'] - before['next_token_accuracy'],
        'code_version': commit, 'code_dirty': dirty, 'source_tree_sha256': source_hash.hexdigest(),
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__, 'platform': platform.platform()},
        'limitations': 'Validation only; not a test-set result, speed benchmark, or language-quality claim.',
    }
    report_path = artifact.parent / f"int8-validation-{secrets.token_hex(8)}.json"
    # Exclusive creation ensures reports from separate runs do not overwrite one another.
    report['report_path'] = str(report_path)
    with report_path.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    return report
