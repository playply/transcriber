from __future__ import annotations

import hashlib
import html
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from google.colab import drive, output, userdata
from google.colab.output import eval_js
from IPython.display import HTML, display

LAUNCHER_BUILD = "bootstrap-v16"
REPO_URL = "https://github.com/playply/transcriber.git"
REPO_DIR = Path("/content/transcriber")
REPO_REF = os.environ.get("TRANSCRIBER_REPO_REF", "main").strip() or "main"
DRIVE_MOUNT = Path("/content/drive")
UI_VENV = Path("/content/transcriber-ui-venv-6.27.0")
CORE_VERSIONS = {
    "whisperx": "3.8.5",
    "transformers": "4.57.6",
    "python-docx": "1.2.0",
}
GRADIO_VERSION = "6.27.0"


def _installed_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def _versions_match(expected: dict[str, str]) -> bool:
    return all(_installed_version(name) == wanted for name, wanted in expected.items())


def _run_streamed(command: list[str], *, env: dict[str, str] | None = None) -> None:
    process = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def _present_ui_link(
    base_url: str,
    access_token: str,
    *,
    label: str,
    auto_open: bool = False,
) -> None:
    magic_url = f"{base_url.rstrip('/')}/login?token={access_token}"
    safe_url = html.escape(magic_url, quote=True)
    safe_label = html.escape(label)
    display(
        HTML(
            '<p><a href="' + safe_url + '" target="_blank" '
            'style="display:inline-block;padding:12px 18px;border-radius:8px;'
            'background:#111;color:#fff;text-decoration:none;font-weight:600;">'
            + safe_label
            + '</a></p>'
        )
    )
    if not auto_open:
        return
    try:
        eval_js(f"window.open({json.dumps(magic_url)}, '_blank')")
        print("✓ Interview Transcriber open request sent to the browser", flush=True)
    except Exception as exc:
        print(
            "Automatic tab opening was blocked or unavailable. "
            "Use one of the Interview Transcriber buttons above. "
            f"Details: {exc}",
            flush=True,
        )


print(f"Interview Transcriber launcher: {LAUNCHER_BUILD}", flush=True)

# 1) Detect GPU. Lack of GPU must not block maintenance work on existing transcripts.
nvidia_smi = shutil.which("nvidia-smi")
gpu_available = False
if nvidia_smi:
    gpu_check = subprocess.run(
        [nvidia_smi],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    gpu_available = gpu_check.returncode == 0

if gpu_available:
    print("✓ GPU available", flush=True)
else:
    print(
        "⚠ GPU unavailable — starting CPU maintenance mode. "
        "Existing transcript/registry operations remain available; new transcription requires a GPU.",
        flush=True,
    )

# 2) Mount Google Drive.
drive.mount(str(DRIVE_MOUNT))
print("✓ Google Drive mounted", flush=True)

# 3) Read the Hugging Face read-only token from Colab Secrets.
try:
    hf_token = userdata.get("HF_TOKEN")
except Exception as exc:
    raise RuntimeError(
        "HF_TOKEN is not available. Add a read-only HF_TOKEN in Colab Secrets "
        "and enable notebook access."
    ) from exc
if not hf_token:
    raise RuntimeError("HF_TOKEN is empty in Colab Secrets.")
print("✓ HF_TOKEN loaded from Colab Secrets", flush=True)

# 4) Get the requested application ref. Production defaults to main; tests may pin a PR branch.
if (REPO_DIR / ".git").exists():
    subprocess.run(
        ["git", "-C", str(REPO_DIR), "fetch", "--quiet", "origin", REPO_REF],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(REPO_DIR), "reset", "--hard", "FETCH_HEAD"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
else:
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(
        ["git", "clone", "--quiet", "--branch", REPO_REF, REPO_URL, str(REPO_DIR)],
        check=True,
    )

repo_head = subprocess.run(
    ["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()
print(f"✓ Repository ready ({repo_head}, ref={REPO_REF})", flush=True)

# 5) Install the tested transcription stack only when it is actually missing/mismatched.
if _versions_match(CORE_VERSIONS):
    print("✓ Transcription dependencies already satisfied", flush=True)
else:
    current = {name: _installed_version(name) for name in CORE_VERSIONS}
    print(f"Installing transcription dependencies (current: {current})...", flush=True)
    print("pip progress:", flush=True)
    try:
        _run_streamed(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                str(REPO_DIR / "requirements.txt"),
                "python-docx==1.2.0",
            ]
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Transcription dependency installation failed. See the pip output above."
        ) from exc

    if not _versions_match(CORE_VERSIONS):
        actual = {name: _installed_version(name) for name in CORE_VERSIONS}
        raise RuntimeError(
            f"Transcription dependency versions are still incorrect after installation: {actual}"
        )
    print("✓ Transcription dependencies installed", flush=True)

# 6) Keep Gradio isolated from WhisperX/pyannote dependencies.
ui_python = UI_VENV / "bin" / "python"
ui_env_ok = False
if ui_python.exists():
    pip_check = subprocess.run(
        [str(ui_python), "-m", "pip", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ui_env_ok = pip_check.returncode == 0

if not ui_env_ok:
    if UI_VENV.exists():
        shutil.rmtree(UI_VENV)

    print("Creating isolated UI environment...", flush=True)
    try:
        _run_streamed(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "virtualenv"]
        )
        _run_streamed([sys.executable, "-m", "virtualenv", str(UI_VENV)])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Could not create the isolated UI environment. See the output above."
        ) from exc

    ui_python = UI_VENV / "bin" / "python"
    pip_check = subprocess.run(
        [str(ui_python), "-m", "pip", "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if pip_check.returncode != 0:
        print(pip_check.stdout)
        raise RuntimeError("The isolated UI environment was created without a working pip.")

ui_gradio_version = subprocess.run(
    [
        str(ui_python),
        "-c",
        "from importlib.metadata import version; print(version('gradio'))",
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
    text=True,
).stdout.strip()

if ui_gradio_version == GRADIO_VERSION:
    print(f"✓ UI dependencies already satisfied (Gradio {GRADIO_VERSION})", flush=True)
else:
    print(
        f"Installing UI dependencies (current Gradio: {ui_gradio_version or 'not installed'})...",
        flush=True,
    )
    print("pip progress:", flush=True)
    try:
        _run_streamed(
            [
                str(ui_python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                f"gradio=={GRADIO_VERSION}",
            ]
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Gradio installation failed. See the pip output above.") from exc

try:
    ui_check = subprocess.run(
        [str(ui_python), "-c", "import gradio; print(gradio.__version__)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
    )
except subprocess.TimeoutExpired as exc:
    raise RuntimeError(
        "Gradio import timed out in the isolated UI environment. "
        "Restart the Colab runtime and run START again."
    ) from exc

if ui_check.returncode != 0:
    print(ui_check.stdout)
    raise RuntimeError("Gradio import check failed in the isolated UI environment.")
if ui_check.stdout.strip() != GRADIO_VERSION:
    raise RuntimeError(
        f"Unexpected Gradio version in UI environment: {ui_check.stdout.strip()}"
    )
print(f"✓ UI environment ready (Gradio {ui_check.stdout.strip()})", flush=True)

# 7) Launch the temporary authenticated Gradio UI and explicitly stream child output.
# Stop any stale UI server left behind by an interrupted launcher run.
subprocess.run(
    ["pkill", "-f", str(REPO_DIR / "ui.py")],
    check=False,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

ui_port = None
for candidate_port in range(7860, 7871):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", candidate_port))
        except OSError:
            continue
        ui_port = candidate_port
        break
if ui_port is None:
    raise RuntimeError("No free local port available for the Gradio UI (7860-7870).")

# Use Colab's authenticated localhost proxy only. The UI is embedded in the
# notebook output; no public tunnel or second app-level login token is needed.
env = os.environ.copy()
env["HF_TOKEN"] = hf_token
env["TRANSCRIBER_DRIVE_ROOT"] = "/content/drive/MyDrive"
ui_access_token = secrets.token_urlsafe(32)
env["TRANSCRIBER_UI_TOKEN"] = ui_access_token
env["TRANSCRIBER_COLAB_PROXY_ONLY"] = "1"
env["TRANSCRIBER_APP_PYTHON"] = sys.executable
env["TRANSCRIBER_GPU_AVAILABLE"] = "1" if gpu_available else "0"
env["TRANSCRIBER_REPO_HEAD"] = repo_head
env["TRANSCRIBER_UI_PORT"] = str(ui_port)
env["PYTHONUNBUFFERED"] = "1"

mode = "GPU transcription mode" if gpu_available else "CPU maintenance mode"
print(f"\nStarting Interview Transcriber ({mode})...", flush=True)
print("Keep this Colab cell running while you use the web UI.", flush=True)
print("Streaming UI startup log below:", flush=True)

ui_process = subprocess.Popen(
    [str(ui_python), "-u", str(REPO_DIR / "ui.py")],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

assert ui_process.stdout is not None
tunnel_process = None
tunnel_log_handle = None
colab_proxy_url = None
ui_link_presented = False
for line in ui_process.stdout:
    print(line, end="", flush=True)
    if line.startswith("TRANSCRIBER_UI_READY|"):
        try:
            colab_proxy_url = eval_js(f"google.colab.kernel.proxyPort({ui_port})")
            print("✓ Authenticated Colab UI ready", flush=True)
        except Exception as exc:
            colab_proxy_url = None
            print(f"Colab proxy URL unavailable: {exc}", flush=True)

        try:
            output.serve_kernel_port_as_iframe(
                ui_port,
                path="/app/",
                height="900",
            )
            print(
                "✓ Interview Transcriber displayed below the START cell",
                flush=True,
            )
            ui_link_presented = True
        except Exception as exc:
            print(
                "Embedded Colab UI unavailable. Restart the START cell. "
                f"Details: {exc}",
                flush=True,
            )

ui_return_code = ui_process.wait()

if tunnel_process is not None and tunnel_process.poll() is None:
    tunnel_process.terminate()
if tunnel_log_handle is not None:
    tunnel_log_handle.close()

if ui_return_code != 0:
    raise RuntimeError(f"Gradio UI process exited with status {ui_return_code}.")
