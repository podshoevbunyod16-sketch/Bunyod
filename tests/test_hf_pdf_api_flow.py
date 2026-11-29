"""API and HTML wiring test: synthetic catalog/download and mock worker only."""
import base64
import time
from pathlib import Path
from fastapi.testclient import TestClient
from modelforge.backend.api import create_app
from modelforge.core.runtime import ModelForgeCore
from test_pdf_dataset import pdf_bytes


def test_catalog_pdf_and_job_api_flow(tmp_path, monkeypatch):
    import modelforge.integrations.huggingface.training as hf
    core = ModelForgeCore(home_dir=tmp_path)
    calls = []
    fake_model = {'repo_id':'mock/qwen', 'license':'synthetic', 'total_size_bytes':10, 'revision':'synthetic'}
    monkeypatch.setattr(core.huggingface, 'search', lambda q, limit=10: [fake_model])
    def fake_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return {'path': str(tmp_path / 'hf_downloads' / 'synthetic'), 'download_name':'synthetic', 'bytes':10}
    monkeypatch.setattr(core.huggingface, 'download', fake_download)
    monkeypatch.setattr(hf, 'finetune', lambda *args, **kwargs: {'status':'completed', 'note':'mock worker outcome'})
    try:
        project = core.projects.create_project('mock api flow')
        with TestClient(create_app(core=core)) as client:
            html = client.get('/').text
            assert 'Hugging Face + PDF' in html and 'api/v1/hf/catalog' in html and 'api/v1/datasets/pdf' in html
            catalog = client.get('/api/v1/hf/catalog?q=mock').json()
            assert catalog['models'] == [fake_model]
            download = client.post('/api/v1/hf/download/mock/qwen', json={'confirmed':True, 'max_bytes':10})
            assert download.status_code == 200 and download.json()['download_name'] == 'synthetic'
            assert calls[0][0] == 'mock/qwen' and calls[0][1]['confirmed'] is True
            raw = pdf_bytes(['alpha beta', 'beta gamma', 'gamma delta'])
            dataset = client.post('/api/v1/datasets/pdf', json={'project_id':project.id, 'name':'pdf',
                'content_base64':base64.b64encode(raw).decode(), 'rights_confirmed':True}).json()
            job = client.post('/api/v1/hf/finetune/jobs', json={'download_name':download.json()['download_name'],
                'dataset_id':dataset['id'], 'license_confirmed':True, 'max_seconds':5, 'method':'lora'})
            assert job.status_code == 200
            for _ in range(100):
                task = client.get('/api/v1/tasks/' + job.json()['id']).json()
                if task['status'] == 'completed': break
                time.sleep(.01)
            assert task['result']['note'] == 'mock worker outcome'
    finally:
        core.shutdown()
