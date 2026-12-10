"""Wire and dispatch parity for the main vault MCP surface."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from obsidian_vault_mcp import auth, config, oauth
from obsidian_vault_mcp.access_control import should_register
from obsidian_vault_mcp.tool_profiles import ProfiledFastMCP

READ_ONLY = frozenset("""
    vault_read vault_batch_read vault_read_section vault_read_smart vault_search
    vault_search_frontmatter vault_semantic_search vault_query vault_answer_context
    vault_entity vault_client_context vault_list vault_recent_changes vault_stats vault_session_start
    policy_legacy_diff policy_lookup policy_packet_check
""".split())
WRITER = READ_ONLY | frozenset("""
    vault_write vault_append vault_patch_section vault_str_replace vault_batch_write
    vault_batch_str_replace vault_batch_frontmatter_update policy_capture policy_base_update_meta policy_annotation_write
""".split())
CORE = frozenset("""
    vault_answer_context vault_query vault_read vault_read_section vault_batch_read vault_search
    vault_list vault_entity vault_client_context vault_write vault_append vault_patch_section vault_str_replace policy_annotation_write
""".split())
BO_READS = frozenset("bo_validate_build_graph bo_authoring_context bo_authoring_job".split())
FULL = WRITER | BO_READS | frozenset("""
    vault_move vault_delete vault_batch_delete bo_create_build bo_create_chain
    bo_author_feature bo_activate_existing_spec
""".split())
EXPECTED = {"full": FULL, "writer": WRITER, "read-only": READ_ONLY, "core": CORE}

# Exact HTTP response bytes captured at 2161e263c607410f5d494c24f8d31ad327f65a12
# with mcp 1.27.0 and the two semantic tools installed.
FULL_BASELINE_SHA256 = "3eb107626fb4db87e8afa9d784508300ac901aa45500fb4ae12f3773586ba2de"
HEADERS = {"Accept": "application/json, text/event-stream"}


def rpc(client, endpoint, method, bearer, **params):
    return client.post(
        endpoint,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        headers={**HEADERS, "Authorization": f"Bearer {bearer}"},
    )


def test_full_tool_list_preserves_existing_tool_bytes(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-c", """
from hashlib import sha256
import json
from starlette.testclient import TestClient
from obsidian_vault_mcp import server

server.SEMANTIC_AVAILABLE = False  # registration already ran; skip background indexing
with TestClient(server.build_app(), base_url="http://localhost:8420") as client:
    response = client.post("/mcp", headers={
        "Accept": "application/json, text/event-stream",
        "Authorization": "Bearer shared-fixture",
    }, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    response.raise_for_status()
    payload = response.json()
    tools = payload["result"]["tools"]
    additions = {"policy_capture", "policy_legacy_diff", "policy_base_update_meta", "policy_annotation_write", "policy_lookup", "policy_packet_check"}
    assert len(tools) == 38
    assert {item["name"] for item in tools if item["name"] in additions} == additions
    payload["result"]["tools"] = [item for item in tools if item["name"] not in additions]
    legacy_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    print(len(payload["result"]["tools"]), sha256(legacy_bytes).hexdigest())
"""],
        env={
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            "VAULT_PATH": str(tmp_path),
            "VAULT_MCP_TOKEN": "shared-fixture",
        },
        capture_output=True, text=True, timeout=60, check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == f"32 {FULL_BASELINE_SHA256}"


@pytest.fixture(params=[
    ("full", "/mcp"),
    ("full", "/mcp/fixture-path"),
    ("read_only", "/mcp/fixture-path"),
])
def wire_app(request, monkeypatch, tmp_path):
    from obsidian_vault_mcp import server

    mode, endpoint = request.param
    ceiling = FULL if mode == "full" else READ_ONLY | BO_READS
    executed = []
    main = ProfiledFastMCP("profile-test", stateless_http=True, json_response=True)

    def tool_body(name):
        def run(payload: str = "") -> str:
            executed.append(name)
            return name
        return run

    for name in FULL:
        if should_register(name, mode):
            main.add_tool(tool_body(name), name=name)

    monkeypatch.setattr(server, "mcp", main)
    monkeypatch.setattr(server, "VAULT_ACCESS_MODE", mode)
    monkeypatch.setattr(auth, "VAULT_MCP_TOKEN", "shared-fixture")
    monkeypatch.setattr(auth, "VAULT_AUTH_PASSWORD", "legacy-fixture")
    monkeypatch.setattr(auth, "TEAMBOT_MCP_TOKEN", "team-fixture")
    monkeypatch.setattr(config, "TEAMBOT_MCP_TOKEN", "team-fixture" if endpoint == "/mcp" else "")
    monkeypatch.setattr(config, "VAULT_PATH", tmp_path)
    monkeypatch.setattr(config, "VAULT_TOKEN_DB", str(tmp_path / "tokens.db"))
    monkeypatch.setattr(config, "VAULT_TOOL_PROFILE_MAP", str(tmp_path / "profiles.json"))
    monkeypatch.setattr(config, "VAULT_TOOL_REFUSAL_LOG", str(tmp_path / "refusals.jsonl"))
    monkeypatch.setattr(oauth, "_db_conn", None)
    monkeypatch.setenv("MCP_SECRET_PATH", endpoint.removeprefix("/mcp/") if endpoint != "/mcp" else "")
    monkeypatch.delenv("VAULT_AUTH_PASSWORD", raising=False)

    (tmp_path / "profiles.json").write_text(json.dumps({
        f"principal-{profile}": profile for profile in EXPECTED
    }))
    for profile in EXPECTED:
        oauth._store_token(f"fixture-{profile}", "api_key", 60, principal=f"principal-{profile}")
        oauth._store_token(f"oauth-fixture-{profile}", "access", 60, principal=f"principal-{profile}")

    try:
        with TestClient(server.build_app(mode), base_url="http://localhost:8420") as client:
            yield client, endpoint, ceiling, executed, tmp_path
    finally:
        oauth._get_db().close()


def test_every_profile_through_sdk_list_and_call(wire_app):
    client, endpoint, ceiling, executed, scratch = wire_app
    user_content = "argument-marker/never-in-refusal-log.md"
    for profile, names in EXPECTED.items():
        for bearer in (f"fixture-{profile}", f"oauth-fixture-{profile}"):
            # Warm the SDK's shared tool metadata cache using a full request.
            warm = rpc(client, endpoint, "tools/list", "shared-fixture")
            assert {t["name"] for t in warm.json()["result"]["tools"]} == ceiling
            allowed = names & ceiling
            # The call checks must work even before a restricted list.
            response = rpc(client, endpoint, "tools/call", bearer, name="vault_delete")
            assert response.json()["result"].get("isError", False) == ("vault_delete" not in allowed)

            listed = rpc(client, endpoint, "tools/list", bearer)
            assert {t["name"] for t in listed.json()["result"]["tools"]} == allowed
            for name in sorted(FULL | {"unknown/request-marker.md"}):
                before = len(executed)
                response = rpc(client, endpoint, "tools/call", bearer, name=name, arguments={"payload": user_content})
                assert response.status_code == 200
                result = response.json()["result"]
                if name in allowed:
                    assert not result.get("isError", False)
                    assert executed[before:] == [name]
                else:
                    assert result["isError"]
                    assert result["content"][0]["text"] == "Tool not available to this client"
                    assert executed[before:] == []
            if endpoint != "/mcp":
                assert rpc(client, "/mcp", "tools/list", bearer).status_code == 403
            team_status = 403 if ceiling != FULL else (401 if endpoint == "/mcp" else 500)
            assert rpc(client, "/mcp/teambot", "tools/list", bearer).status_code == team_status

    refusal_content = (scratch / "refusals.jsonl").read_text()
    assert user_content not in refusal_content
    assert "request-marker" not in refusal_content
    refusals = [json.loads(line) for line in refusal_content.splitlines()]
    expected_events = 2 * sum(
        len(FULL - (names & ceiling)) + 1 + ("vault_delete" not in names & ceiling)
        for names in EXPECTED.values()
    )
    assert len(refusals) == expected_events
    for event in refusals:
        assert event.keys() == {"timestamp", "principal", "profile", "tool", "outcome"}
        assert event["timestamp"].endswith("+00:00")
        assert event["principal"] == f"principal-{event['profile']}"
        assert event["outcome"] == "refused"
        assert event["tool"] == "<unknown>" or event["tool"] not in EXPECTED[event["profile"]] & ceiling


def test_refusal_survives_unwritable_log(wire_app, monkeypatch):
    client, endpoint, _, executed, scratch = wire_app
    monkeypatch.setattr(config, "VAULT_TOOL_REFUSAL_LOG", str(scratch))  # directory, not a writable file
    result = rpc(client, endpoint, "tools/call", "fixture-read-only", name="vault_delete")
    assert result.json()["result"]["isError"]
    assert executed == []
