"""Request identity, map reloading, and authorization negative controls."""

import json

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from obsidian_vault_mcp import auth, config, mutation_ledger, oauth
from obsidian_vault_mcp.access_context import access_context


@pytest.fixture
def identity_app(monkeypatch, tmp_path):
    import obsidian_vault_mcp.tool_profiles as profiles

    monkeypatch.setattr(config, "VAULT_AUTH_PASSWORD", "legacy-fixture")
    monkeypatch.setattr(config, "VAULT_TOKEN_DB", str(tmp_path / "tokens.db"))
    monkeypatch.setattr(config, "VAULT_TOOL_PROFILE_MAP", "")
    monkeypatch.setattr(config, "VAULT_SERVICE_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(oauth, "_db_conn", None)
    monkeypatch.setattr(auth, "VAULT_AUTH_PASSWORD", "legacy-fixture")
    monkeypatch.setattr(auth, "VAULT_MCP_TOKEN", "shared-fixture")
    monkeypatch.setattr(auth, "principal_map", profiles.PrincipalMap())
    monkeypatch.setenv("VAULT_MUTATION_LEDGER_MODE", "on")
    monkeypatch.setenv("VAULT_MUTATION_LEDGER_DIR", str(tmp_path))

    async def handler(request):
        identity = access_context.get()
        if request.query_params.get("write"):
            mutation_ledger.record(mutation_ledger.MutationEvent("vault_write", "fixture.md", "create", "success"))
        return JSONResponse(vars(identity) if identity else None)

    app = Starlette(routes=[Route("/mcp", handler), Route("/health", handler)])
    app.add_middleware(auth.BearerAuthMiddleware)
    client = TestClient(app)
    yield client, tmp_path / "tool-profiles.json"
    if oauth._db_conn is not None:
        oauth._db_conn.close()


def get(client, bearer=None, path="/mcp"):
    headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
    return client.get(path, headers=headers)


def test_legacy_principals_logged_and_attributed(identity_app, caplog):
    client, profile_map = identity_app
    # The built-ins remain full independently of contents of the optional map.
    profile_map.write_text('{"legacy_bearer":"read-only","legacy_oauth":"unrecognized"}')
    oauth._store_token("oauth-fixture", "access", 60)
    with caplog.at_level("INFO", logger=auth.__name__):
        for bearer, principal, source in (
            ("shared-fixture", "legacy_bearer", "bearer"),
            ("oauth-fixture", "legacy_oauth", "oauth"),
        ):
            response = get(client, bearer, "/mcp?write=1")
            assert response.json() == {"principal_id": principal, "profile": "full", "source": source}
            assert get(client, path="/health").json() is None
            assert get(client).status_code == 401
            assert access_context.get() is None
            assert f"principal '{principal}'" in caplog.text
            assert bearer not in caplog.text

    events = mutation_ledger.query_events(limit=10)
    assert {event["actor"] for event in events} == {"legacy_bearer", "legacy_oauth"}


def test_unmapped_key_never_falls_back_to_full(identity_app, monkeypatch):
    client, profile_map = identity_app
    monkeypatch.setattr(auth, "VAULT_AUTH_PASSWORD", "")
    oauth._store_token("api-fixture", "api_key", 60, principal="staff")
    assert get(client, "api-fixture").status_code in {401, 403}
    profile_map.write_text('{"staff":"read-only","legacy_oauth":"full"}')
    assert get(client, "api-fixture").json() == {
        "principal_id": "staff", "profile": "read-only", "source": "api_key",
    }
    for bearer, kind, principal in (
        ("reserved-fixture", "api_key", "legacy_oauth"),
        ("anonymous-fixture", "api_key", None),
        ("anonymous-oauth-fixture", "access", None),
        ("refresh-fixture", "refresh", "staff"),
    ):
        oauth._store_token(bearer, kind, 60, principal=principal)
        assert get(client, bearer).status_code in {401, 403}
    oauth._store_token("expired-fixture", "api_key", -60, principal="staff")
    assert get(client, "expired-fixture").status_code == 401
    profile_map.unlink()
    assert get(client, "api-fixture").status_code in {401, 403}


def test_map_hot_reload_last_good_and_unknown_profile(identity_app):
    client, profile_map = identity_app
    oauth._store_token("api-fixture", "api_key", 60, principal="staff")
    profile_map.write_text("{")
    assert get(client, "api-fixture").status_code == 403
    profile_map.write_text('{"staff":"read-only"}')
    assert get(client, "api-fixture").json()["profile"] == "read-only"
    profile_map.write_text('{"staff":"full","staff":"writer"}')
    assert get(client, "api-fixture").json()["profile"] == "read-only"
    profile_map.write_text('{"staff":"writer"}')
    assert get(client, "api-fixture").json()["profile"] == "writer"
    profile_map.write_text('{"staff":"unrecognized"}')
    assert get(client, "api-fixture").status_code == 403
    profile_map.write_text("{")
    assert get(client, "api-fixture").status_code == 403
