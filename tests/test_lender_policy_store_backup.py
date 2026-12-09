import ast
import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import parse_qs, unquote, urlsplit

import pytest


@pytest.fixture
def backup(caplog):
    from scripts import lender_policy_store_backup

    caplog.set_level(logging.INFO, logger=lender_policy_store_backup.LOG.name)
    return lender_policy_store_backup


class Response(io.BytesIO):
    def __init__(self, status, payload):
        super().__init__(json.dumps(payload).encode())
        self.status = status


class FakeGraph:
    def __init__(self, backup):
        self.backup = backup
        self.entries = {"root": {}}
        self.uploads = []
        self.fragments = []
        self.sessions = {}
        self.race = None
        self.fail_fragment = False
        self.needs_auth = False
        self.paginate = False

    def folder(self, parent, name):
        item_id = f"folder-{len(self.entries)}"
        item = {"id": item_id, "name": name, "folder": {}}
        self.entries[parent][name] = item
        self.entries[item_id] = {}
        return item

    def file(self, parent, name, size):
        item = {"name": name, "size": size, "file": {}}
        self.entries[parent][name] = item
        return item

    def fail(self, request, code):
        raise HTTPError(request.full_url, code, "synthetic-token-for-tests", {}, io.BytesIO())

    def open(self, request, *, timeout):
        url = urlsplit(request.full_url)
        if url.hostname == "upload.invalid":
            assert request.get_method() == "PUT"
            assert request.get_header("Authorization") is None
            byte_range = request.get_header("Content-range")
            self.fragments.append(byte_range)
            start, end, size = map(int, byte_range.removeprefix("bytes ").replace("/", "-").split("-"))
            assert len(request.data) == end - start + 1
            if self.fail_fragment:
                self.fail_fragment = False
                self.fail(request, 503)
            if end + 1 < size:
                return Response(202, {})
            parent, name, behavior = self.sessions[url.path]
            return self.finish(request, parent, name, size, behavior, "session")

        assert url.hostname == "graph.microsoft.com"
        assert request.get_header("Authorization") == "Bearer synthetic-token-for-tests"
        if self.needs_auth:
            self.fail(request, 401)
        path = url.path.split(f"/drives/", 1)[1].split("/", 1)[1]
        method = request.get_method()
        query = parse_qs(url.query)
        if path.endswith("/children"):
            parent = path.removesuffix("/children").removeprefix("items/")
            if method == "GET":
                items = list(self.entries[parent].values())
                if self.paginate and len(items) > 1:
                    if "$skiptoken" in query:
                        return Response(200, {"value": items[1:]})
                    # Graph may return an alternate encoding of the drive ID.
                    base = request.full_url.split("?")[0].replace("%21", "!")
                    return Response(200, {"value": items[:1], "@odata.nextLink": base + "?$skiptoken=2"})
                return Response(200, {"value": items})
            assert method == "POST"
            body = json.loads(request.data)
            assert body == {"name": body["name"], "folder": {}, self.backup.CONFLICT_KEY: "fail"}
            if body["name"] in self.entries[parent]:
                self.fail(request, 409)
            return Response(201, self.folder(parent, body["name"]))

        parent, name, action = path.removeprefix("items/").split(":/")
        name = unquote(name)
        if self.race == name:
            self.file(parent, name, 79)
            self.race = None
        if action == "createUploadSession":
            assert method == "POST"
            behavior = json.loads(request.data)["item"][self.backup.CONFLICT_KEY]
            upload_path = f"/{len(self.sessions)}"
            self.sessions[upload_path] = (parent, name, behavior)
            return Response(200, {"uploadUrl": "https://upload.invalid" + upload_path})
        assert action == "content" and method == "PUT"
        if request.get_header("If-none-match") == "*" and name in self.entries[parent]:
            self.fail(request, 412)
        return self.finish(request, parent, name, len(request.data), query[self.backup.CONFLICT_KEY][0], "simple")

    def finish(self, request, parent, name, size, behavior, method):
        if name in self.entries[parent] and behavior == "fail":
            self.fail(request, 409)
        self.uploads.append((method, name, size))
        return Response(201, self.file(parent, name, size))


@pytest.fixture
def setup(backup, tmp_path):
    config = backup.Config(str(tmp_path / "store"), backup.DEFAULT_DRIVE, backup.DEFAULT_FOLDER)
    graph = FakeGraph(backup)
    alerts = []

    def run(mode, token_provider=lambda: "synthetic-token-for-tests", override=config):
        return backup.run(
            mode, override, token_provider, lambda drive, token: backup.GraphClient(drive, token, graph),
            lambda message: alerts.append(message) or True,
        )

    return config, graph, alerts, run


def store_file(config, name, content=b"123"):
    path = Path(config.store) / "ABC" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def remote_lender(config, graph):
    root = graph.entries["root"][config.folder]["id"]
    return graph.entries[root]["ABC"]["id"]


def test_copy_original_and_sidecar_is_idempotent(setup, caplog):
    config, graph, alerts, run = setup
    source = store_file(config, "original #1.pdf")
    sidecar = store_file(config, "original #1.pdf.json", b"sidecar")
    assert run("copy") == 0
    graph.paginate = True
    assert run("copy") == 0
    assert run("check") == 0
    assert sorted(graph.uploads) == [("simple", source.name, 3), ("simple", sidecar.name, 7)]
    assert "copy copied=0 skipped=2 mismatched=0 failed=0" in caplog.text
    assert not alerts
    assert source.read_bytes() == b"123"
    assert sidecar.read_bytes() == b"sidecar"
    assert source.name not in caplog.text
    assert "synthetic-token-for-tests" not in caplog.text


def test_large_upload_fragments_and_retry(setup, backup):
    config, graph, _, run = setup
    store_file(config, "a-at-limit.pdf", b"x" * backup.SIMPLE_LIMIT)
    size = backup.FRAGMENT_SIZE + 17
    store_file(config, "b-large.pdf", b"y" * size)
    graph.fail_fragment = True
    assert run("copy") == 1
    assert graph.uploads == [("simple", "a-at-limit.pdf", backup.SIMPLE_LIMIT)]
    assert run("copy") == 0
    assert graph.uploads[-1] == ("session", "b-large.pdf", size)
    first = f"bytes 0-{backup.FRAGMENT_SIZE - 1}/{size}"
    assert graph.fragments == [first, first, f"bytes {backup.FRAGMENT_SIZE}-{size - 1}/{size}"]


@pytest.mark.parametrize("size", [3, 4 * 1024 * 1024 + 1])
def test_concurrent_remote_file_cannot_be_overwritten(setup, size):
    config, graph, _, run = setup
    name = "concurrent.pdf"
    store_file(config, name, b"x" * size)
    graph.race = name
    assert run("copy") == 1
    assert graph.entries[remote_lender(config, graph)][name]["size"] == 79
    assert not graph.uploads


def test_existing_mismatch_is_skipped_and_reported(setup, caplog):
    config, graph, alerts, run = setup
    store_file(config, "original.pdf")
    assert run("copy") == 0
    store_file(config, "original.pdf", b"larger")
    assert run("copy") == 0
    assert graph.uploads == [("simple", "original.pdf", 3)]
    assert "copy copied=0 skipped=0 mismatched=1 failed=0" in caplog.text
    assert run("check") == 1
    assert "missing=0 mismatched=1 unexpected=0" in alerts[0]


def test_check_alerts_once_with_all_inventory_differences(setup, caplog):
    config, graph, alerts, run = setup
    store_file(config, "wrong-size.pdf")
    assert run("copy") == 0
    store_file(config, "missing.pdf")
    store_file(config, "wrong-size.pdf", b"larger")
    root = graph.entries["root"][config.folder]["id"]
    extra_code = graph.folder(root, "XYZ")
    graph.file(extra_code["id"], "unexpected.pdf", 3)
    caplog.clear()
    assert run("check") == 1
    assert len(alerts) == len(caplog.records) == 1
    assert "missing=1 mismatched=1 unexpected=1" in alerts[0]


def test_clients_drive_refused_before_token_or_graph(setup, backup, caplog):
    config, graph, alerts, run = setup
    store_file(config, "original.pdf")
    blocked = backup.Config(config.store, backup.CLIENTS_DRIVE.lower(), config.folder)

    def forbidden():
        pytest.fail("The Clients drive must be refused before token acquisition")

    assert run("copy", forbidden, blocked) == 1
    assert run("check", forbidden, blocked) == 1
    assert "refused Clients drive" in caplog.text
    assert graph.entries == {"root": {}}


@pytest.mark.parametrize("mode", ["copy", "check"])
@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_empty_is_no_op(setup, mode, missing, caplog):
    config, _, alerts, run = setup
    if not missing:
        (Path(config.store) / "ABC").mkdir(parents=True)
    assert run(mode, lambda: pytest.fail("Empty store should not acquire a token")) == 0
    assert "nothing to copy" in caplog.text
    assert not alerts


@pytest.mark.parametrize("failure", ["no-token", "provider-error", "rejected-token"])
def test_unrefreshable_sign_in_stops_and_alerts(setup, failure, caplog):
    config, graph, alerts, run = setup
    store_file(config, "original.pdf")
    graph.needs_auth = failure == "rejected-token"

    def token_provider():
        if failure == "provider-error":
            raise RuntimeError("synthetic-token-for-tests")
        return "synthetic-token-for-tests" if graph.needs_auth else None

    assert run("copy", token_provider) == 1
    assert len(alerts) == len(caplog.records) == 1
    assert "silent sign-in failed" in caplog.text
    assert "synthetic-token-for-tests" not in caplog.text + alerts[0]
    assert graph.entries == {"root": {}}


@pytest.mark.parametrize("accounts, succeeds", [([], False), (["existing"], False), (["existing"], True), (["a", "b"], False)])
def test_m365_adapter_uses_only_existing_silent_identity(backup, monkeypatch, accounts, succeeds):
    calls = []
    scopes = ["existing delegated scopes"]

    def acquire(selected_scopes, *, account):
        calls.append("silent")
        assert selected_scopes is scopes and account == "existing"
        return {"access_token": "synthetic-token-for-tests"} if succeeds else {}

    app = SimpleNamespace(get_accounts=lambda: accounts, acquire_token_silent=acquire)
    server = SimpleNamespace(
        _build_msal_app=lambda: (app, "shared cache"), SCOPES=scopes,
        _save_cache=lambda cache: calls.append(("save", cache)),
    )
    monkeypatch.setattr(backup.importlib, "import_module", lambda name: server)
    assert backup.m365_token() == ("synthetic-token-for-tests" if succeeds else None)
    assert calls == (["silent"] if len(accounts) == 1 else []) + ([("save", "shared cache")] if succeeds else [])


def test_source_is_read_only_and_links_are_skipped(setup, backup, tmp_path, monkeypatch):
    config, graph, _, run = setup
    file = store_file(config, "original.pdf")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.pdf").write_bytes(b"private")
    (file.parent / "link.pdf").symlink_to(outside / "private.pdf")
    (Path(config.store) / "OTHER").symlink_to(outside)
    original_open = backup.os.open

    def readonly(path, flags, *args, **kwargs):
        assert flags & (backup.os.O_WRONLY | backup.os.O_RDWR | backup.os.O_CREAT | backup.os.O_TRUNC) == 0
        assert flags & backup.os.O_NOFOLLOW
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(backup.os, "open", readonly)
    assert run("copy") == 0
    assert graph.uploads == [("simple", file.name, 3)]


def test_static_copy_only_operations(backup):
    tree = ast.parse(Path(backup.__file__).read_text())
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert not {node.attr.lower() for node in calls if isinstance(node, ast.Attribute)} & {
        "delete", "remove", "unlink", "rename", "replace", "rmdir", "rmtree", "write_bytes", "write_text",
    }
    assert {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
            and isinstance(node.value, str) and node.value in {"GET", "POST", "PUT", "PATCH", "DELETE"}} == {
        "GET", "POST", "PUT",
    }
    assert backup.CONFLICT_BEHAVIOR == "fail"
