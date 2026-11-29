"""Provider contract and safety tests; no external network calls."""
import pytest
from fastapi.testclient import TestClient
from modelforge.backend.api import create_app
from modelforge.core.runtime import ModelForgeCore
from modelforge.security.permissions import PermissionDeniedError


def test_offline_rejects_hostname_prefix_confusion_and_old_db_record(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        p = core.providers.register_provider('fake-local', 'openai_compatible', 'http://localhost.evil.example/v1', default_model='x')
        assert p['is_external'] is True
        core.db.execute('UPDATE llm_providers SET is_external = 0 WHERE id = ?', (p['id'],))
        core.set_mode('offline')
        with pytest.raises(PermissionDeniedError):
            core.providers.test_provider(p['id'])
        with pytest.raises(PermissionDeniedError):
            core.providers.complete('test', provider_id=p['id'])
        for url in ['http://localhost:8080/v1', 'http://127.0.0.1:8000/v1', 'http://[::1]:8000/v1']:
            assert core.providers.register_provider('local', 'openai_compatible', url)['is_external'] is False
    finally:
        core.shutdown()


@pytest.mark.parametrize('url', ['http://169.254.169.254/latest', 'http://10.0.0.1/v1', 'https://user:password@example.com', 'file:///tmp/x', 'https://example.com/v1?token=secret'])
def test_unsafe_endpoint_rejected_before_storing_secret(tmp_path, url):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        with pytest.raises(ValueError):
            core.providers.register_provider('unsafe', 'openai_compatible', url, api_key='syntheticsecret')
        assert not core.secrets.list_secret_names()
    finally:
        core.shutdown()


def test_no_unverified_training_claims_and_capabilities_api(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        p = core.providers.register_provider('Groq label only', 'openai_compatible', 'https://example.org/v1')
        assert p['capabilities']['training'] == 'unknown'
        assert p['capabilities']['finetuning'] == 'unknown'
        assert p['capabilities']['account_permissions'] == 'unknown'
        with TestClient(create_app(core=core)) as client:
            assert client.get(f"/api/v1/providers/{p['id']}/capabilities").json()['capabilities'] == p['capabilities']
    finally:
        core.shutdown()


def test_http_errors_never_echo_credentials(tmp_path, monkeypatch):
    import httpx
    core = ModelForgeCore(home_dir=tmp_path)
    secret = 'synthetic-nonstandard-credential'
    class MockClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, *args, **kwargs):
            return httpx.Response(403, text='server reflected ' + secret)
        def post(self, *args, **kwargs):
            return httpx.Response(403, text='server reflected ' + secret)
    monkeypatch.setattr(httpx, 'Client', MockClient)
    try:
        p = core.providers.register_provider('mock', 'openai_compatible', 'https://example.org/v1', api_key=secret, default_model='x')
        res = core.providers.test_provider(p['id'])
        assert res['ok'] is False and secret not in str(res)
        with pytest.raises(RuntimeError) as exc:
            core.providers.complete('hello', provider_id=p['id'])
        assert secret not in str(exc.value)
    finally:
        core.shutdown()


def test_desktop_scaffold_does_not_touch_android(tmp_path, monkeypatch):
    from scripts import prepare_flutter_platforms as prepare
    monkeypatch.setattr(prepare, 'FLUTTER_DIR', tmp_path)
    for platform in ('windows', 'linux', 'macos'):
        (tmp_path / platform).mkdir()
    def forbidden(*args, **kwargs):
        raise AssertionError('desktop-only may not configure Android')
    calls = []
    monkeypatch.setattr(prepare, 'configure_android_offline', forbidden)
    monkeypatch.setattr(prepare, 'patch_android_manifest', forbidden)
    monkeypatch.setattr(prepare, 'run_cmd', lambda cmd, cwd: calls.append(cmd))
    assert prepare.main(['--desktop-only']) == 0
    assert calls == [['flutter', 'pub', 'get']]
    assert not (tmp_path / 'android').exists()


def test_litellm_import_is_not_a_connection_test(tmp_path, monkeypatch):
    import sys
    import types
    monkeypatch.setitem(sys.modules, 'litellm', types.ModuleType('litellm'))
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        p = core.providers.register_provider('lite', 'litellm', 'http://localhost:5000')
        assert p['is_external'] is True
        result = core.providers.test_provider(p['id'])
        assert result['ok'] is False and result['error_type'] == 'not_verified'
        core.set_mode('offline')
        with pytest.raises(PermissionDeniedError):
            core.providers.test_provider(p['id'])
    finally:
        core.shutdown()


def test_invalid_endpoint_api_returns_validation_error(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        with TestClient(create_app(core=core)) as client:
            response = client.post('/api/v1/providers', json={'name':'unsafe', 'provider_type':'openai_compatible', 'base_url':'http://169.254.169.254/'})
            assert response.status_code == 422
    finally:
        core.shutdown()
