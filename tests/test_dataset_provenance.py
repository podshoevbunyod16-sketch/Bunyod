"""Provenance and dataset integrity tests with synthetic records."""
import hashlib
import json
from pathlib import Path
import pytest
from modelforge.core.runtime import ModelForgeCore


def test_dataset_manifest_has_seed_hashes_and_rejects_split_mutation(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        p = core.projects.create_project('data provenance')
        text = 'alpha one\nbeta two\ngamma three\ndelta four'
        ds = core.datasets.ingest_dataset(p.id, 'synthetic', text, license_name='synthetic', seed=123)
        info = core.datasets.get_dataset(ds['id'])
        provenance = info['provenance']
        path = Path(info['stored_path']).parent / 'splits.json'
        assert provenance['seed'] == 123
        assert provenance['source_sha256'] == hashlib.sha256(text.encode()).hexdigest()
        assert provenance['split_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert core.datasets.load_splits(ds['id'])['test']
        data = json.loads(path.read_text())
        data['test'] = ['do not replace the fixed test set']
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match='split integrity'):
            core.datasets.load_splits(ds['id'])
    finally:
        core.shutdown()


def test_legacy_dataset_without_manifest_remains_readable(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        p = core.projects.create_project('legacy')
        ds = core.datasets.ingest_dataset(p.id, 'synthetic', 'first\nsecond\nthird')
        (Path(ds['stored_path']).parent / 'provenance.json').unlink()
        # Simulate an actual pre-migration row, which has no manifest hash in SQLite.
        validation = dict(ds['validation'])
        validation.pop('provenance_sha256')
        core.db.execute('UPDATE datasets SET validation_json = ? WHERE id = ?', (json.dumps(validation), ds['id']))
        assert core.datasets.get_dataset(ds['id'])['provenance'] is None
        assert core.datasets.load_splits(ds['id'])['train']
    finally:
        core.shutdown()


def test_dataset_clean_file_mutation_is_detected(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        p = core.projects.create_project('integrity')
        ds = core.datasets.ingest_dataset(p.id, 'synthetic', 'one\ntwo\nthree')
        Path(ds['stored_path']).write_text('tampered')
        with pytest.raises(ValueError, match='content integrity'):
            core.datasets.load_splits(ds['id'])
    finally:
        core.shutdown()


def test_manifest_removal_is_detected_for_new_dataset(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        p = core.projects.create_project('manifest')
        ds = core.datasets.ingest_dataset(p.id, 'synthetic', 'one\ntwo\nthree')
        (Path(ds['stored_path']).parent / 'provenance.json').unlink()
        with pytest.raises(ValueError, match='provenance integrity'):
            core.datasets.load_splits(ds['id'])
    finally:
        core.shutdown()


def test_training_rejects_missing_validation_and_split_leakage():
    from modelforge.datasets.manager import DatasetManager
    with pytest.raises(ValueError, match='separate nonempty'):
        DatasetManager.validate_training_splits({'train':['only'], 'val':[], 'test':[]})
    with pytest.raises(ValueError, match='shared across splits'):
        DatasetManager.validate_training_splits({'train':['Hello  WORLD'], 'val':['hello world'], 'test':[]})
    DatasetManager.validate_training_splits({'train':['one'], 'val':['two'], 'test':['three']})
