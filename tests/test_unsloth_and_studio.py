"""Honest Unsloth status and preserved Web Studio controls; no Unsloth runtime mock."""
from html.parser import HTMLParser
from fastapi.testclient import TestClient
from modelforge.backend.api import create_app
from modelforge.core.runtime import ModelForgeCore
from modelforge.integrations.huggingface import unsloth_status


def test_unsloth_package_is_not_reported_as_training_capability(tmp_path, monkeypatch):
    monkeypatch.setattr(unsloth_status.util, 'find_spec', lambda _: object())
    monkeypatch.setattr(unsloth_status.metadata, 'version', lambda _: 'synthetic-version')
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        with TestClient(create_app(core=core)) as client:
            res = client.get('/api/v1/hf/unsloth/status')
            assert res.status_code == 200
            data = res.json()
            assert data['package_installed'] and data['package_version'] == 'synthetic-version'
            assert data['training_available'] is False
            assert data['integration_status'] == 'not_implemented'
            assert data['hardware_compatibility'] == 'not_checked'
            assert 'not Unsloth' in data['legacy_hf_status']
    finally:
        core.shutdown()


def test_web_studio_preserves_sections_and_has_disabled_unsloth_control(tmp_path):
    class Extract(HTMLParser):
        def __init__(self):
            super().__init__(); self.ids = set(); self.disabled_unsloth = False
        def handle_starttag(self, tag, attrs):
            attr = dict(attrs)
            if 'id' in attr:
                assert attr['id'] not in self.ids
                self.ids.add(attr['id'])
            if tag == 'button' and 'disabled' in attr and 'Unsloth' in attr.get('title', ''):
                self.disabled_unsloth = True
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        with TestClient(create_app(core=core)) as client:
            html = client.get('/').text
        parser = Extract(); parser.feed(html)
        assert parser.disabled_unsloth
        assert {'tab-dashboard','tab-chat','tab-models','tab-training','tab-agents','tab-promptedit',
                'tab-research','tab-mcp','tab-monitor','themeToggle','unslothTitle','hfFolder',
                'hfDataset','hfOut','trainModelId'} <= parser.ids
        assert 'data-theme="light"' in html and 'localStorage' in html
        assert 'прежнюю PEFT LoRA-задачу' in html
        assert 'api/v1/hf/unsloth/status' in html
    finally:
        core.shutdown()


def test_unsloth_api_fails_closed_without_running_peft(tmp_path, monkeypatch):
    import modelforge.integrations.huggingface.training as hf
    core = ModelForgeCore(home_dir=tmp_path)
    calls = []
    monkeypatch.setattr(hf, 'finetune', lambda *a, **kw: calls.append(kw))
    try:
        with TestClient(create_app(core=core)) as client:
            data = {'download_name':'unused', 'dataset_id':'unused', 'license_confirmed':True,
                    'max_seconds':10, 'backend':'unsloth', 'method':'lora'}
            for endpoint in ('/api/v1/hf/finetune', '/api/v1/hf/finetune/jobs'):
                response = client.post(endpoint, json=data)
                assert response.status_code == 501
                assert 'will not be substituted' in response.json()['detail']
            assert not calls
    finally:
        core.shutdown()
