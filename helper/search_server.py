"""Provision and run HikariLM's loopback-only SearXNG instance."""

import fcntl
import json
import os
import secrets
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from helper import engine, store

REPOSITORY = "https://github.com/searxng/searxng.git"
REVISION = "8394d4f5bd83c6ef9487d03c2eace3f5b71047f7"
ENGINES = ("google", "brave", "mwmbl")
_start_lock = threading.Lock()
_worker_lock = threading.Lock()
_closing = False
_worker = None
_url = ""


def _prepare(root: Path, log) -> tuple[Path, Path]:
    source = root / "source"
    venv = root / "venv"
    python = venv / "bin" / "python"
    stamp = root / "revision"
    # Different HikariLM processes can share the same data directory.
    with (root / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if python.is_file() and (source / "searx" / "webapp.py").is_file() and stamp.is_file():
            if stamp.read_text().strip() == REVISION:
                return source, python

        base_python = engine.find_python(11, 14)
        if not base_python:
            raise ValueError("HikariLM's SearXNG server needs Python 3.11 through 3.14.")
        print("Setting up HikariLM's local SearXNG server…", flush=True)
        stamp.unlink(missing_ok=True)
        commands = (
            ["git", "init", "--quiet", str(source)],
            ["git", "-C", str(source), "fetch", "--quiet", "--depth=1", REPOSITORY, REVISION],
            ["git", "-C", str(source), "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            [base_python, "-m", "venv", str(venv)],
            [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
             "-r", str(source / "requirements.txt")],
        )
        for command in commands:
            with _worker_lock:
                if _closing:
                    raise ValueError("HikariLM is shutting down.")
            subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=180)
        stamp.write_text(REVISION + "\n")
    return source, python


def _settings(path: Path) -> None:
    # JSON is valid YAML. The settings file lives in a private directory.
    settings = {
        "use_default_settings": {"engines": {"keep_only": list(ENGINES)}},
        "general": {"enable_metrics": False},
        "search": {"formats": ["html", "json"]},
        "server": {"secret_key": secrets.token_hex(32), "limiter": False, "image_proxy": False},
        "engines": [{"name": name, "disabled": False} for name in ENGINES],
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(settings, handle)


def _stop_worker(worker: subprocess.Popen) -> None:
    worker.stdin.close()
    try:
        worker.wait(timeout=2)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait()


def url() -> str:
    global _worker, _url
    with _start_lock:
        with _worker_lock:
            if _closing:
                raise ValueError("HikariLM is shutting down.")
            if _worker is not None and _worker.poll() is None:
                return _url
            if _worker is not None:
                _worker.stdin.close()
                _worker = None
                _url = ""

        root = (store.home() / "searxng").resolve()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        log_path = root / "searxng.log"
        worker = None
        try:
            with log_path.open("ab") as log, tempfile.TemporaryDirectory(dir=root) as directory:
                source, python = _prepare(root, log)
                config = Path(directory) / "settings.yml"
                port_file = Path(directory) / "port"
                _settings(config)
                env = dict(os.environ, PYTHONPATH=str(source), SEARXNG_SETTINGS_PATH=str(config))
                with _worker_lock:
                    if _closing:
                        raise ValueError("HikariLM is shutting down.")
                    worker = _worker = subprocess.Popen(
                        [str(python), str(Path(__file__).with_name("searxng_worker.py").resolve()), str(port_file)],
                        cwd=source, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                deadline = time.monotonic() + 20
                while worker.poll() is None and time.monotonic() < deadline:
                    if port_file.exists():
                        port = port_file.read_text().strip()
                        if port.isdecimal():
                            with _worker_lock:
                                if _closing:
                                    raise ValueError("HikariLM is shutting down.")
                                _url = f"http://127.0.0.1:{port}"
                                return _url
                    time.sleep(0.05)
                raise OSError("SearXNG did not start")
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"Could not start HikariLM's SearXNG server. See {log_path}.") from error
        finally:
            if worker is not None and not _url:
                with _worker_lock:
                    if _worker is worker:
                        _worker = None
                        _stop_worker(worker)


def stop() -> None:
    global _closing, _worker, _url
    with _worker_lock:
        _closing = True
        worker, _worker = _worker, None
        _url = ""
    if worker is not None:
        _stop_worker(worker)
