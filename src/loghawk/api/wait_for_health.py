"""Gate local Web UI startup on a successful LogHawk API health response."""
import argparse
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit


def check_port(bind_url):
    # Another checkout may still be serving the same port.
    bind = urlsplit(bind_url)
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(bind.hostname, bind.hostname)
    try:
        with socket.create_connection((host, bind.port), timeout=2):
            raise RuntimeError(f"API port {bind.port} is already in use. Stop the existing server first.")
    except ConnectionRefusedError:
        pass


def healthy(url, timeout):
    endpoint = urlsplit(url)
    connection = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    client = connection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        client.request("GET", "/api/v1/health")
        response = client.getresponse()
        if response.status != 200:
            return False
        data = json.loads(response.read(4096))
        return isinstance(data, dict) and data.get("status") == "ok"
    except (HTTPException, OSError, ValueError):
        return False
    finally:
        client.close()


def wait_for_health(url, running, timeout=90):
    deadline = time.monotonic() + timeout
    while running():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"The API did not become healthy within {timeout} seconds.")
        if healthy(url, min(2, remaining)) and running():
            return
        time.sleep(min(0.5, remaining))
    raise RuntimeError("The API process exited during startup.")


def _alive(pid):
    # Bash owns and reaps this child. Windows uses Popen.poll() instead.
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    from loghawk.config import LH_API_SERVER_BIND_URL, LH_API_SERVER_URL

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-port", action="store_true")
    group.add_argument("--pid", type=int, help="Bash API child process")
    group.add_argument("--start-windows", action="store_true", help="Launch the Windows API in its own console")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.pid is not None and (args.pid < 1 or os.name != "posix"):
        parser.error("--pid requires a positive POSIX process ID")
    if args.start_windows and os.name != "nt":
        parser.error("--start-windows requires Windows")
    if not args.check_port and args.log is None:
        parser.error("--log is required when waiting for the API")

    child = None
    try:
        if args.check_port or args.start_windows:
            check_port(LH_API_SERVER_BIND_URL)
        if args.check_port:
            return 0
        if args.start_windows:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with args.log.open("wb") as log:
                child = subprocess.Popen(
                    [sys.executable, "-u", "-m", "loghawk.api.server"],
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                    stdout=log, stderr=subprocess.STDOUT,
                )
        print(f"Waiting for LogHawk API. Startup log: {args.log}", flush=True)
        wait_for_health(LH_API_SERVER_URL, lambda: child.poll() is None if child else _alive(args.pid))
        print(f"LogHawk API ready at {LH_API_SERVER_URL}")
        return 0
    except (OSError, RuntimeError, KeyboardInterrupt) as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        print(f"API startup failed. {exc} Web UI startup cancelled.", file=sys.stderr)
        if args.log and args.log.is_file():
            print(f"Check the API log at {args.log}", file=sys.stderr)
            with args.log.open("rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 8192))
                if b"KeyError: 'investigation_id'" in log.read():
                    print("Possible interrupted database setup at revision 0021. Stop LogHawk "
                          "and preview the server database with python -m "
                          "loghawk.database.recover_partial_install --database PATH", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
