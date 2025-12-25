from narrative_system.config import get_settings, reset_settings_cache


def test_default_settings(monkeypatch):
    reset_settings_cache()
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    settings = get_settings()
    assert settings.openai_api_key == "test"
    assert settings.qdrant_url.startswith("http")
