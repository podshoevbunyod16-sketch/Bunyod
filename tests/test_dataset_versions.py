"""Dataset version tests use synthetic inline inputs only."""
import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from modelforge.backend.api import create_app
from modelforge.core.runtime import ModelForgeCore


def test_append_versions_preserve_holdouts_and_parent(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('synthetic versioning')
        parent = core.datasets.ingest_dataset(project.id, 'data', '\n'.join(f'record {i}' for i in range(20)), seed=42, license_name='synthetic')
        original_split = core.datasets.load_splits(parent['id'])
        files = [Path(parent['stored_path']), Path(parent['stored_path']).parent / 'splits.json', Path(parent['stored_path']).parent / 'provenance.json']
        before = [f.read_bytes() for f in files]
        delta = 'brand new 1\nbrand new 2'
        child = core.datasets.append_training_version(parent['id'], delta, license_name='synthetic', rights_confirmed=True)
        version_split = core.datasets.load_splits(child['id'])
        assert child['id'] != parent['id'] and child['project_id'] == parent['project_id']
        assert version_split['train'] == original_split['train'] + ['brand new 1', 'brand new 2']
        assert version_split['val'] == original_split['val'] and version_split['test'] == original_split['test']
        assert [f.read_bytes() for f in files] == before
        info = child['provenance']['lineage']
        assert info['parent_id'] == parent['id'] and info['parent_manifest_verified']
        assert info['addition_sha256'] == hashlib.sha256(delta.encode()).hexdigest()
        assert info['parent_clean_sha256'] == parent['sha256'] and child['license'] == 'unspecified'
        grandchild = core.datasets.append_training_version(child['id'], 'brand new 3', rights_confirmed=True)
        assert [d['id'] for d in core.datasets.version_lineage(grandchild['id'])] == [grandchild['id'], child['id'], parent['id']]
        assert core.datasets.load_splits(grandchild['id'])['test'] == original_split['test']
    finally:
        core.shutdown()


def test_version_rejects_leakage_duplicate_bad_rights_and_corrupt_parent(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('synthetic rejects')
        parent = core.datasets.ingest_dataset(project.id, 'data', 'one\ntwo\nthree\nfour')
        splits = core.datasets.load_splits(parent['id'])
        with pytest.raises(ValueError, match='rights'):
            core.datasets.append_training_version(parent['id'], 'new')
        with pytest.raises(ValueError, match='duplicates'):
            core.datasets.append_training_version(parent['id'], '  '+splits['test'][0].upper()+'  ', rights_confirmed=True)
        with pytest.raises(ValueError, match='duplicates'):
            core.datasets.append_training_version(parent['id'], 'new\n NEW ', rights_confirmed=True)
        with pytest.raises(ValueError, match='UTF-8'):
            core.datasets.append_training_version(parent['id'], b'\xff', rights_confirmed=True)
        Path(parent['stored_path']).write_text('changed')
        with pytest.raises(ValueError, match='integrity'):
            core.datasets.append_training_version(parent['id'], 'new', rights_confirmed=True)
    finally:
        core.shutdown()


def test_legacy_version_labels_unknown_provenance_and_checks_content(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('synthetic legacy')
        parent = core.datasets.ingest_dataset(project.id, 'data', 'one\ntwo\nthree')
        (Path(parent['stored_path']).parent / 'provenance.json').unlink()
        validation = dict(parent['validation']); validation.pop('provenance_sha256')
        core.db.execute('UPDATE datasets SET validation_json = ? WHERE id = ?', (json.dumps(validation), parent['id']))
        child = core.datasets.append_training_version(parent['id'], 'four', rights_confirmed=True)
        assert child['provenance']['lineage']['parent_manifest_verified'] is False
        assert len(core.datasets.version_lineage(child['id'])) == 2
    finally:
        core.shutdown()


def test_version_api_requires_rights_and_protects_origin(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('api')
        parent = core.datasets.ingest_dataset(project.id, 'data', 'one\ntwo\nthree')
        with TestClient(create_app(core=core)) as client:
            url = f"/api/v1/datasets/{parent['id']}/versions"
            assert client.post(url, json={'content':'four'}).status_code == 400
            assert client.post(url, json={'content':'four', 'rights_confirmed':True}, headers={'origin':'https://evil.example'}).status_code == 403
            response = client.post(url, json={'content':'four', 'rights_confirmed':True, 'license':'synthetic'})
            assert response.status_code == 200
            child = response.json()
            lineage = client.get(f"/api/v1/datasets/{child['id']}/lineage")
            assert lineage.status_code == 200 and len(lineage.json()['versions']) == 2
            assert client.post('/api/v1/datasets/missing/versions', json={'content':'x','rights_confirmed':True}).status_code == 404
    finally:
        core.shutdown()


def test_cli_version_and_lineage(tmp_path, capsys):
    from modelforge.cli.main import main
    home = tmp_path / 'home'
    core = ModelForgeCore(home_dir=home)
    try:
        project = core.projects.create_project('cli')
        parent = core.datasets.ingest_dataset(project.id, 'data', 'one\ntwo\nthree')
    finally:
        core.shutdown()
    addition = tmp_path / 'new.txt'
    addition.write_text('four', encoding='utf-8')
    args = ['--home', str(home), 'dataset', 'append-version', parent['id'], '--file', str(addition)]
    assert main(args) == 1
    capsys.readouterr()
    assert main(args + ['--confirm-rights', '--license', 'synthetic']) == 0
    child = json.loads(capsys.readouterr().out)
    assert main(['--home', str(home), 'dataset', 'lineage', child['id']]) == 0
    lineage = json.loads(capsys.readouterr().out)
    assert [d['id'] for d in lineage['versions']] == [child['id'], parent['id']]


def test_lineage_rejects_legacy_parent_changed_after_derivation(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('legacy lineage')
        parent = core.datasets.ingest_dataset(project.id, 'data', 'one\ntwo\nthree')
        (Path(parent['stored_path']).parent / 'provenance.json').unlink()
        validation = dict(parent['validation']); validation.pop('provenance_sha256')
        core.db.execute('UPDATE datasets SET validation_json = ? WHERE id = ?', (json.dumps(validation), parent['id']))
        child = core.datasets.append_training_version(parent['id'], 'four', rights_confirmed=True)
        Path(parent['stored_path']).write_text('changed')
        with pytest.raises(ValueError, match='integrity'):
            core.datasets.version_lineage(child['id'])
    finally:
        core.shutdown()


def test_manifest_without_db_anchor_is_not_claimed_verified(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('unanchored manifest')
        parent = core.datasets.ingest_dataset(project.id, 'synthetic', 'one\ntwo\nthree')
        validation = dict(parent['validation']); validation.pop('provenance_sha256')
        core.db.execute('UPDATE datasets SET validation_json = ? WHERE id = ?', (json.dumps(validation), parent['id']))
        child = core.datasets.append_training_version(parent['id'], 'four', rights_confirmed=True)
        assert child['provenance']['lineage']['parent_manifest_verified'] is False
    finally:
        core.shutdown()
