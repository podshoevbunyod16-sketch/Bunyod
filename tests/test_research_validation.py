"""Synthetic regression: research selection does not consume held-out test."""
from modelforge.core.runtime import ModelForgeCore


def test_comparative_study_uses_only_validation(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('validation regression')
        ds = core.datasets.ingest_dataset(project.id, 'synthetic', '\n'.join('record number '+str(i) for i in range(20)), seed=42)
        splits = core.datasets.load_splits(ds['id'])
        assert splits['val'] and splits['test']
        seen = []
        original = core.evaluation.evaluate_model
        def observe(*args, **kwargs):
            seen.append(kwargs.copy())
            return original(*args, **kwargs)
        monkeypatch.setattr(core.evaluation, 'evaluate_model', observe)
        core.research.run_comparative_study(project_id=project.id, question='Synthetic comparison',
            epochs=1, d_model=16, n_layers=1, dataset_id=ds['id'])
        assert len(seen) == 2
        assert all(call.get('eval_texts') == splits['val'] and not call.get('dataset_id') for call in seen)
        assert core.datasets.load_splits(ds['id']) == splits
    finally:
        core.shutdown()
