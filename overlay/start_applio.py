"""Launch the local Applio installation, reusing an already running instance."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser
sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from workbench_health import BUILD, health, instance_id

ROOT = Path(__file__).resolve().parent
APP = ROOT / "Applio"
ADDRESS = "http://127.0.0.1:6969"
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)

def ready():
    try:
        with urllib.request.urlopen(ADDRESS + "/studio-health", timeout=2) as response:
            config = json.load(response)
        expected = health()
        return (expected.get("ready") is True and config.get("ready") is True
                and config.get("service") == "studio-workbench"
                and config.get("instance_id") == instance_id()
                and config.get("build") == BUILD
                and config.get("release_id") == expected.get("release_id")
                and config.get("manifest_sha256") == expected.get("manifest_sha256"))
    except Exception:
        return False

if not ready():
    # Do not silently start a second instance on a nearby port when another
    # application or an older 本地 build already owns the bookmarked address.
    import socket
    with socket.socket() as check:
        occupied = check.connect_ex(("127.0.0.1", 6969)) == 0
    if occupied:
        print("6969 端口已有其他或旧版工作台，请关闭旧进程后重新启动。")
        sys.exit(1)
    environment = os.environ.copy()
    environment["GRADIO_ANALYTICS_ENABLED"] = "False"
    environment["HF_HOME"] = str(ROOT / "cache" / "huggingface")
    # Use the configured upstream endpoint.
    environment["TORCH_HOME"] = str(ROOT / "cache" / "torch")
    environment["MPLCONFIGDIR"] = str(ROOT / "cache" / "matplotlib")
    environment["PATH"] = str(APP) + os.pathsep + str(APP / "env" / "Scripts") + os.pathsep + environment.get("PATH", "")
    environment["PYTHONUTF8"] = "1"
    with (LOGS / "applio.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(
            [str(APP / "env" / "python.exe"), "-u", "app.py", "--server-name", "127.0.0.1", "--port", "6969"],
            cwd=APP, env=environment, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    (LOGS / "applio-process.json").write_text(json.dumps({"pid": process.pid, "url": ADDRESS}), encoding="utf-8")
    for attempt in range(120):
        if ready():
            break
        if process.poll() is not None:
            print("Applio stopped during startup. See:", LOGS / "applio.log")
            sys.exit(1)
        if attempt % 10 == 0:
            print("Starting Applio. Log:", LOGS / "applio.log", flush=True)
        time.sleep(1)
    else:
        print("Applio is still preparing. See:", LOGS / "applio.log")
        sys.exit(1)

print(ADDRESS)
if "--no-browser" not in sys.argv:
    webbrowser.open(ADDRESS)
