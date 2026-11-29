"""Real ModelForge-only INT8 export/reload tests with synthetic NumPy models."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors import safe_open
from safetensors.numpy import save_file
from modelforge.backend.api import create_app
from modelforge.core.runtime import ModelForgeCore
from modelforge.inference.int8 import export_int8, load_int8, FORMAT
from modelforge.training.checkpoints import load_checkpoint


def test_int8_real_checkpoint_roundtrip_and_forward(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('synthetic int8')
        model = core.models.create_from_prompt(project.id, 'tiny GRU for Russian')
        from modelforge.training.engine import TrainingRunConfig
        core.training.train(model['id'], TrainingRunConfig(epochs=1, seed=42))
        model = core.models.get_model(model['id'])
        checkpoint = Path(model['latest_checkpoint'])
        old_weights = (checkpoint / 'weights.npz').read_bytes()
        original = load_checkpoint(checkpoint)
        out = core.registry.export_model(model['id'], 'mf-int8')
        assert out['format'] == FORMAT and out['tensor_count'] > 0
        assert out['int8_tensor_bytes'] * 4 == out['float32_tensor_bytes']
        assert 0 <= out['weight_rmse'] <= out['max_absolute_weight_error']
        assert (checkpoint / 'weights.npz').read_bytes() == old_weights
        assert out['sha256'] == hashlib.sha256(Path(out['path']).read_bytes()).hexdigest()
        restored = load_int8(out['path'])
        assert set(restored['weights']) == set(original['weights'])
        scales = json.loads(restored['metadata']['scales'])
        for key, ref in original['weights'].items():
            assert restored['weights'][key].shape == ref.shape
            assert np.max(np.abs(ref - restored['weights'][key])) <= scales[key] / 2 + 1e-7
        ids = np.asarray([[1, 3, 4]], dtype=np.int64)
        before = original['model'].forward(ids, training=False).data
        after = restored['model'].forward(ids, training=False).data
        assert before.shape == after.shape and np.isfinite(after).all()
        assert not np.array_equal(before, after)
        assert out['runtime'].startswith('dequantize')
        with pytest.raises(ValueError, match='overwrite'):
            export_int8(checkpoint, checkpoint / 'weights.npz')
    finally:
        core.shutdown()


def test_int8_rejects_modified_tensors_and_manifest(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('tamper')
        model = core.models.create_from_prompt(project.id, 'tiny GRU')
        path = Path(core.registry.export_model(model['id'], 'mf-int8')['path'])
        with safe_open(str(path), framework='np') as f:
            metadata = f.metadata()
            tensors = {k: f.get_tensor(k).copy() for k in f.keys()}
        key = next(k for k, v in tensors.items() if v.size)
        tensors[key].flat[0] = 126 if tensors[key].flat[0] != 126 else 125
        bad = tmp_path / 'tampered.safetensors'
        save_file(tensors, str(bad), metadata=metadata)
        with pytest.raises(ValueError, match='tensor integrity'):
            load_int8(bad)
        with safe_open(str(path), framework='np') as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        metadata['source_weights_sha256'] = 'altered'
        save_file(tensors, str(bad), metadata=metadata)
        with pytest.raises(ValueError, match='manifest integrity'):
            load_int8(bad)
    finally:
        core.shutdown()


def test_int8_api_and_cli_exports(tmp_path, capsys):
    from modelforge.cli.main import main
    home = tmp_path / 'api'
    core = ModelForgeCore(home_dir=home)
    try:
        project = core.projects.create_project('api int8')
        model = core.models.create_from_prompt(project.id, 'tiny GRU')
        with TestClient(create_app(core=core)) as client:
            response = client.post(f"/api/v1/models/{model['id']}/export", json={'format':'mf-int8'})
            assert response.status_code == 200
            assert response.json()['format'] == FORMAT
            result = client.post('/api/v1/inference/generate', json={
                'model_id': model['id'], 'prompt': 'Hello', 'max_tokens': 4, 'quantization': 'mf-int8'})
            assert result.status_code == 200, result.text
            assert result.json()['tokens_generated'] > 0
            assert 'dequantized to float32' in result.json()['quantization']
    finally:
        core.shutdown()
    assert main(['--home', str(home), 'export', '--model', model['id'], '--format', 'mf-int8']) == 0
    assert json.loads(capsys.readouterr().out)['format'] == FORMAT
    assert main(['--home', str(home), '--json', 'model', 'generate', '--model', model['id'], '--prompt', 'Hello', '--max-tokens', '4', '--quantization', 'mf-int8']) == 0
    assert json.loads(capsys.readouterr().out)['quantization'].startswith('mf-int8')


def test_int8_rejects_mismatched_tokenizer_before_generation(tmp_path):
    from modelforge.inference.engine import GenerationConfig
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('tokenizer binding')
        model = core.models.create_from_prompt(project.id, 'tiny GRU')
        out = core.registry.export_model(model['id'], 'mf-int8')
        tok_path = Path(model['tokenizer_path'])
        tok_path.write_bytes(tok_path.read_bytes() + b' ')
        with pytest.raises(ValueError, match='does not match'):
            core.inference.generate(model['id'], 'hello', GenerationConfig(max_tokens=1), checkpoint_path=out['path'])
    finally:
        core.shutdown()


def test_int8_rejects_nonfinite_source_without_artifact(tmp_path, monkeypatch):
    import modelforge.inference.int8 as int8
    source = tmp_path / 'checkpoint'
    source.mkdir()
    monkeypatch.setattr(int8, 'load_checkpoint', lambda path: {'weights': {'bad': np.array([np.nan], dtype=np.float32)}})
    path = tmp_path / 'out.safetensors'
    with pytest.raises(ValueError, match='non-finite'):
        int8.export_int8(source, path)
    assert not path.exists()


def test_int8_evaluation_uses_only_frozen_validation_and_records_report(tmp_path, monkeypatch):
    import modelforge.evaluation.quantization as comparison
    from modelforge.training.engine import TrainingRunConfig
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('quant validation')
        model = core.models.create_from_prompt(project.id, 'tiny GRU')
        dataset = core.datasets.ingest_dataset(project.id, 'synthetic', '\n'.join(f'validation test sample {i}' for i in range(20)), seed=42)
        train = core.training.train(model['id'], TrainingRunConfig(epochs=1, seed=42), dataset_id=dataset['id'])
        assert train['metrics']['weights_changed']
        original_split = core.datasets.load_splits(dataset['id'])
        split_path = Path(dataset['stored_path']).parent / 'splits.json'
        split_bytes = split_path.read_bytes()
        core.registry.export_model(model['id'], 'mf-int8')
        seen = []
        build = comparison._build_token_windows
        def capture(texts, *args, **kwargs):
            seen.extend(texts)
            return build(texts, *args, **kwargs)
        monkeypatch.setattr(comparison, '_build_token_windows', capture)
        report = comparison.compare_int8(core, model['id'], dataset['id'])
        assert seen == original_split['val']
        assert not set(seen) & set(original_split['test'])
        assert split_path.read_bytes() == split_bytes
        assert report['split'] == 'val' and report['split_sha256'] == hashlib.sha256(split_bytes).hexdigest()
        assert report['evaluated_tokens'] > 0
        assert report['loss_delta'] == report['int8_restored_fp32']['loss'] - report['baseline']['loss']
        assert json.loads(Path(report['report_path']).read_text()) == report
        assert report['seed'] is None and report['source_tree_sha256']
        with TestClient(create_app(core=core)) as client:
            response = client.post(f"/api/v1/models/{model['id']}/quantization/evaluate", json={'dataset_id':dataset['id']})
            assert response.status_code == 200 and response.json()['split'] == 'val'
            response = client.post(f"/api/v1/models/{model['id']}/quantization/evaluate", json={'dataset_id':dataset['id']}, headers={'origin':'https://evil.example'})
            assert response.status_code == 403
        from modelforge.cli.main import main
        assert main(['--home', str(tmp_path), 'model', 'compare-int8', '--model', model['id'], '--dataset', dataset['id']]) == 0
        core.training.train(model['id'], TrainingRunConfig(epochs=1, seed=43), dataset_id=dataset['id'])
        with pytest.raises(ValueError, match='current checkpoint'):
            comparison.compare_int8(core, model['id'], dataset['id'])
    finally:
        core.shutdown()


def test_int8_zero_subnormal_large_and_scalar_shapes(tmp_path, monkeypatch):
    import modelforge.inference.int8 as int8
    source = tmp_path / 'checkpoint'
    source.mkdir()
    arrays = {'zero': np.zeros((2, 3), dtype=np.float32),
              'tiny': np.array([np.nextafter(np.float32(0), np.float32(1)), 0], dtype=np.float32),
              'large': np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max], dtype=np.float32),
              'scalar': np.array(1.0, dtype=np.float32)}
    monkeypatch.setattr(int8, 'load_checkpoint', lambda path: {'weights': arrays,
        'manifest': {'spec': {}, 'weights_sha256': ''}, 'tokenizer_path': ''})
    path = tmp_path / 'special.safetensors'
    result = int8.export_int8(source, path)
    with safe_open(str(path), framework='np') as f:
        metadata = f.metadata()
        scales = json.loads(metadata['scales'])
        for key, reference in arrays.items():
            data = f.get_tensor(key)
            assert data.dtype == np.int8 and data.shape == reference.shape
            restored = (data.astype(np.float64) * scales[key]).astype(np.float32)
            assert np.isfinite(restored).all()
            assert np.all(np.abs(reference.astype(np.float64) - restored.astype(np.float64)) <= scales[key] / 2 + 1e-45)
    assert result['parameter_count'] == sum(v.size for v in arrays.values())
