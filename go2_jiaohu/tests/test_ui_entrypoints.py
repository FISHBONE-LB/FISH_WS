"""Common/legacy entry dispatch and script preview, without device access."""
import os
import fcntl
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("arguments,expected", [
    ([], "scene"),
    (["--interaction"], "scene"),
    (["--navigation"], "scene"),
    (["--legacy-ui", "--navigation"], "legacy"),
])
def test_main_dispatch_preserves_arguments(monkeypatch, arguments, expected):
    calls = []
    monkeypatch.setitem(sys.modules, "scene_ui", SimpleNamespace(
        main=lambda: calls.append(("scene", sys.argv[1:]))))
    monkeypatch.setitem(sys.modules, "legacy_ui", SimpleNamespace(
        main=lambda: calls.append(("legacy", sys.argv[1:]))))
    monkeypatch.setattr(sys, "argv", ["main.py", *arguments])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT/"go2_jiaohu/main.py"), run_name="__main__")
    assert calls == [(expected, [arg for arg in arguments if arg != "--legacy-ui"])]


@pytest.mark.parametrize("script", ["run_ui.sh", "run_scene_ui.sh"])
def test_common_scripts_preview_without_environment_or_lock(tmp_path, script):
    # An unavailable runtime directory also verifies preview bypasses the real
    # shared device lock rather than trying to connect/start a second live UI.
    image = tmp_path/"preview.png"
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen",
           "PYTHONNOUSERSITE": "1", "XDG_RUNTIME_DIR": str(tmp_path/"absent")}
    result = subprocess.run(["bash", str(ROOT/"scripts"/script), "--preview",
        "--scene", "forest", "--screenshot", str(image)],
        env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("script", ["run_ui.sh", "run_scene_ui.sh"])
@pytest.mark.parametrize("arguments", [[], ["--legacy-ui"]])
def test_live_entry_refuses_a_shared_ui_lock(tmp_path, script, arguments):
    lock = tmp_path/f"bangbang-ui-{os.getuid()}.lock"
    with lock.open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(["bash", str(ROOT/"scripts"/script), *arguments],
            env={**os.environ, "XDG_RUNTIME_DIR": str(tmp_path)},
            capture_output=True, text=True, timeout=5)
    assert result.returncode == 1
    assert "已拒绝重复启动" in result.stderr
