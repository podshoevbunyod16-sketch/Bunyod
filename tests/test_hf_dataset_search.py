"""Synthetic HF dataset metadata; no external network and no data downloads."""
from fastapi.testclient import TestClient
import pytest
from modelforge.core.runtime import ModelForgeCore
from modelforge.backend.api import create_app
from modelforge.integrations.huggingface.catalog import HuggingFaceError


def test_dataset_discovery_exposes_only_returned_license(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    queries = []
    def fake_json(path, params=None):
        queries.append((path, params))
        if path == '/api/datasets':
            return [{'id':'mock/one'}, {'id':'mock/two'}]
        if path.endswith('/one'):
            return {'sha':'fixture-only', 'cardData':{'license':'mit'}, 'gated':False, 'private':False}
        return {'tags':['license:other']}
    monkeypatch.setattr(core.huggingface, '_json', fake_json)
    try:
        with TestClient(create_app(core=core)) as client:
            response = client.get('/api/v1/hf/datasets/search?q=synthetic')
            assert response.status_code == 200
            data = response.json()
            assert data['datasets'][0]['license'] == 'mit'
            assert data['datasets'][1]['license'] is None
            assert 'no dataset was downloaded' in data['warning']
            assert [p for p, _ in queries] == ['/api/datasets', '/api/datasets/mock/one', '/api/datasets/mock/two']
            assert client.get('/api/v1/hf/datasets/search?q=').status_code == 422
    finally:
        core.shutdown()


def test_dataset_discovery_respects_offline_mode(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        core.set_mode('offline')
        with pytest.raises(HuggingFaceError, match='Offline'):
            core.huggingface.search_datasets('synthetic')
    finally:
        core.shutdown()
