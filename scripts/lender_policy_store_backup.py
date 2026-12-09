"""Copy lender originals to SharePoint and check the off-box inventory."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import json
import logging
import os
from pathlib import Path
import re
import stat
import sys
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

DEFAULT_STORE = "/home/ben_sum/lender-policy-store"
DEFAULT_DRIVE = "b!Ydz3cd_9NEmD3LbcwsRZJvo-v7sqDNJBkZ4bDSl3vizt_7ngYnwgQ6PRQ_5iGl8N"
CLIENTS_DRIVE = "b!Ydz3cd_9NEmD3LbcwsRZJvo-v7sqDNJBkZ4bDSl3vizqmdOlN8z8QoTvvbClZEEL"
DEFAULT_FOLDER = "Lender Policy Originals"
M365_DIR = "/mnt/c/Users/Ben Sum/m365-mcp"
LOG_PATH = "/home/ben_sum/logs/lender-policy-store-backup.log"
GRAPH = "https://graph.microsoft.com/v1.0"
CONFLICT_KEY = "@microsoft.graph.conflictBehavior"
CONFLICT_BEHAVIOR = "fail"
SIMPLE_LIMIT = 4 * 1024 * 1024
FRAGMENT_SIZE = 16 * 320 * 1024
READ_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
READ_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
LOG = logging.getLogger("lender_policy_store_backup")


@dataclass(frozen=True)
class Config:
    store: str
    drive: str
    folder: str

    @classmethod
    def from_env(cls):
        return cls(
            os.getenv("LENDER_POLICY_STORE", DEFAULT_STORE),
            os.getenv("LENDER_POLICY_BACKUP_DRIVE_ID", DEFAULT_DRIVE),
            os.getenv("LENDER_POLICY_BACKUP_FOLDER", DEFAULT_FOLDER),
        )


def m365_token():
    """Use the server's shared cache and public-client factory, silently."""
    sys.path.insert(0, M365_DIR)
    try:
        m365 = importlib.import_module("server")
    finally:
        sys.path.pop(0)
    app, cache = m365._build_msal_app()
    accounts = app.get_accounts()
    if len(accounts) != 1:
        return None
    result = app.acquire_token_silent(m365.SCOPES, account=accounts[0])
    if result and result.get("access_token"):
        m365._save_cache(cache)
        return result["access_token"]
    return None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GraphError(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


class SignInFailed(Exception):
    pass


class GraphClient:
    def __init__(self, drive, token, opener=None):
        self.base = f"{GRAPH}/drives/{quote(drive, safe='')}"
        self.token = token
        self.opener = opener if opener is not None else build_opener(NoRedirect())

    def _request(self, method, url, *, data=None, headers=None, delegated=True):
        headers = dict(headers or {})
        if delegated:
            headers["Authorization"] = f"Bearer {self.token}"
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with self.opener.open(req, timeout=90) as response:
                body = response.read()
                return response.status, json.loads(body) if body else {}
        except HTTPError as exc:
            with exc:
                if delegated and exc.code == 401:
                    raise SignInFailed from None
                raise GraphError(exc.code) from None

    def children(self, parent):
        path = f"{self.base}/{parent}/children"
        expected = urlsplit(path)
        query = urlencode({"$select": "id,name,size,file,folder,remoteItem"})
        url = f"{path}?{query}"
        items = {}
        while url:
            page_url = urlsplit(url)
            if (page_url.scheme, page_url.netloc, unquote(page_url.path)) != (
                expected.scheme, expected.netloc, unquote(expected.path)
            ):
                raise ValueError("Invalid children page URL")
            _, page = self._request("GET", url)
            items.update((item["name"], item) for item in page["value"])
            url = page.get("@odata.nextLink")
        return items

    def create_folder(self, parent, name):
        body = {"name": name, "folder": {}, CONFLICT_KEY: CONFLICT_BEHAVIOR}
        try:
            _, item = self._request(
                "POST", f"{self.base}/{parent}/children",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
            )
            return item
        except GraphError as exc:
            if exc.status != 409:
                raise
            return self.children(parent)[name]

    def upload(self, parent, name, source, size):
        path = f"{self.base}/{parent}:/{quote(name, safe='')}:/"
        if size <= SIMPLE_LIMIT:
            query = urlencode({CONFLICT_KEY: CONFLICT_BEHAVIOR})
            content = source.read(size + 1)
            if len(content) != size:
                raise OSError("File size changed")
            self._request(
                "PUT", f"{path}content?{query}", data=content,
                headers={"Content-Type": "application/octet-stream", "If-None-Match": "*"},
            )
            return

        _, session = self._request(
            "POST", f"{path}createUploadSession",
            data=json.dumps({"item": {CONFLICT_KEY: CONFLICT_BEHAVIOR}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        upload_url = session["uploadUrl"]
        address = urlsplit(upload_url)
        if address.scheme != "https" or not address.hostname or address.username is not None:
            raise ValueError("Invalid upload URL")
        for offset in range(0, size, FRAGMENT_SIZE):
            length = min(FRAGMENT_SIZE, size - offset)
            chunk = source.read(length)
            if len(chunk) != length:
                raise OSError("File size changed")
            end = offset + length
            status, _ = self._request(
                "PUT", upload_url, data=chunk, delegated=False,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(length),
                    "Content-Range": f"bytes {offset}-{end - 1}/{size}",
                },
            )
            expected = (200, 201) if end == size else (202,)
            if status not in expected:
                raise GraphError(status)


@contextmanager
def readonly_fd(path, flags, *, parent=None):
    fd = os.open(path, flags, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def inventory(root):
    codes = {}
    with os.scandir(root) as entries:
        for code in entries:
            if not code.is_dir(follow_symlinks=False):
                continue
            with readonly_fd(code.name, READ_DIR, parent=root) as directory:
                with os.scandir(directory) as files:
                    sizes = {
                        file.name: file.stat(follow_symlinks=False).st_size
                        for file in files if file.is_file(follow_symlinks=False)
                    }
            if sizes:
                codes[code.name] = sizes
    return codes


def folder_parent(item):
    if "folder" not in item or "remoteItem" in item:
        raise ValueError("Expected a folder in the destination drive")
    return f"items/{quote(item['id'], safe='')}"


def file_matches(item, size):
    return "file" in item and "remoteItem" not in item and item.get("size") == size


def copy(graph, root, local, folder):
    backup = graph.children("root").get(folder)
    if backup is None:
        backup = graph.create_folder("root", folder)
    backup_parent = folder_parent(backup)
    remote_codes = graph.children(backup_parent)
    copied = skipped = mismatched = failed = 0
    for code, files in local.items():
        try:
            lender = remote_codes.get(code)
            if lender is None:
                lender = graph.create_folder(backup_parent, code)
            parent = folder_parent(lender)
            remote = graph.children(parent)
            with readonly_fd(code, READ_DIR, parent=root) as directory:
                for name, size in files.items():
                    item = remote.get(name)
                    if item is not None:
                        if file_matches(item, size):
                            skipped += 1
                        else:
                            mismatched += 1
                        continue
                    try:
                        with readonly_fd(name, READ_FILE, parent=directory) as fd:
                            opened = os.fstat(fd)
                            if not stat.S_ISREG(opened.st_mode) or opened.st_size != size:
                                raise OSError("File changed")
                            with os.fdopen(fd, "rb", closefd=False) as source:
                                graph.upload(parent, name, source, size)
                        copied += 1
                    except (OSError, ValueError, GraphError, KeyError):
                        failed += 1
        except (OSError, ValueError, GraphError, KeyError):
            failed += len(files)
    LOG.info("copy copied=%d skipped=%d mismatched=%d failed=%d", copied, skipped, mismatched, failed)
    return int(bool(failed))


def check_inventory(graph, local, folder):
    backup = graph.children("root").get(folder)
    remote = {} if backup is None else graph.children(folder_parent(backup))
    missing = mismatched = unexpected = 0
    for code in local.keys() | remote.keys():
        files = local.get(code, {})
        lender = remote.get(code)
        if lender is None:
            missing += len(files)
            continue
        if "folder" not in lender or "remoteItem" in lender:
            missing += len(files)
            unexpected += 1
            continue
        other = graph.children(folder_parent(lender))
        missing += len(files.keys() - other.keys())
        unexpected += len(other.keys() - files.keys())
        mismatched += sum(not file_matches(other[name], files[name]) for name in files.keys() & other.keys())
    return missing, mismatched, unexpected


def telegram_alert(message):
    # Inherited at runtime from with-secrets.sh, as for daily-cron-digest.sh.
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat = os.environ["TELEGRAM_CHAT_ID"]
    body = json.dumps({"chat_id": chat, "text": message}).encode()
    request = Request(
        f"https://api.telegram.org/bot{token}/sendMessage", data=body,
        headers={"Content-Type": "application/json"},
    )
    with build_opener(NoRedirect()).open(request, timeout=30) as response:
        return json.load(response).get("ok") is True


def notify(alert, message):
    try:
        return "sent" if alert(message) else "failed"
    except Exception:
        return "failed"


def run(mode, config, token_provider=m365_token, graph_factory=GraphClient, alert=telegram_alert):
    if config.drive.casefold() == CLIENTS_DRIVE.casefold():
        LOG.error("%s refused Clients drive", mode)
        return 1
    if not re.fullmatch(r"[A-Za-z0-9_!-]+", config.drive) or not config.folder or config.folder in {".", ".."} or any(
        char in config.folder for char in "/\\"
    ):
        LOG.error("%s invalid configuration", mode)
        return 1
    try:
        try:
            root = os.open(os.path.normpath(config.store), READ_DIR)
        except FileNotFoundError:
            LOG.info("%s nothing to copy", mode)
            return 0
        try:
            local = inventory(root)
            if not local:
                LOG.info("%s nothing to copy", mode)
                return 0
            try:
                token = token_provider()
            except Exception:
                raise SignInFailed from None
            if not token:
                raise SignInFailed
            graph = graph_factory(config.drive, token)
            if mode == "copy":
                return copy(graph, root, local, config.folder)
            missing, mismatched, unexpected = check_inventory(graph, local, config.folder)
        finally:
            os.close(root)
    except SignInFailed:
        delivery = notify(alert, "Lender policy backup stopped. M365 silent sign-in failed.")
        LOG.error("%s M365 silent sign-in failed alert=%s", mode, delivery)
        return 1
    except (OSError, ValueError, GraphError, KeyError, TypeError):
        if mode == "check":
            delivery = notify(alert, "Lender policy backup check could not compare inventories.")
            LOG.error("check failed alert=%s", delivery)
        else:
            LOG.error("copy failed")
        return 1

    counts = f"missing={missing} mismatched={mismatched} unexpected={unexpected}"
    if missing or mismatched or unexpected:
        delivery = notify(alert, f"Lender policy backup check found differences. {counts}")
        LOG.error("check %s alert=%s", counts, delivery)
        return 1
    LOG.info("check %s", counts)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("copy", "check"))
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    try:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(LOG_PATH)
    except OSError:
        print("Lender policy backup could not open its log.", file=sys.stderr)
        return 1
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    # The operation logger is the only output sink for the backup.
    logging.getLogger().addHandler(logging.NullHandler())
    return run(args.mode, Config.from_env())


if __name__ == "__main__":
    sys.exit(main())
