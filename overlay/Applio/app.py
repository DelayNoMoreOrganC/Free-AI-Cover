# Make sure the config file exists
import os
import shutil
import sys

# We need the CWD for finding the config file, but while we're at it, add it to sys.path
now_dir = os.getcwd()
sys.path.append(now_dir)
os.environ["GRADIO_TEMP_DIR"] = os.path.join(os.path.dirname(now_dir), "cache", "gradio")

from assets.updater import ensure_not_updating

ensure_not_updating(now_dir)

from rvc.lib.terminal import start_capture

start_capture()

# TODO: This path is regenerated all over the place in Applio
# should probably be in a static module for everything to reference
CONFIG_PATH = os.path.join(now_dir, "assets", "config.json")
os.environ.setdefault("APPLIO_CONFIG_FILE", CONFIG_PATH)

# The base config file to start from
CONFIG_TEMPLATE_PATH = os.path.join(now_dir, "assets", "config_template.json")

if not os.path.exists(CONFIG_PATH):
    print("Config file not found. Creating fresh from template.")
    shutil.copy(CONFIG_TEMPLATE_PATH, CONFIG_PATH)

# Plataform config
from rvc.lib.platform import platform_config

platform_config()

import argparse
import gradio as gr
import pathlib
import logging

DEFAULT_SERVER_NAME = "127.0.0.1"
DEFAULT_PORT = 6969
MAX_PORT_ATTEMPTS = 10

_ARG_PARSER = argparse.ArgumentParser(
    description="Applio Web UI",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
_ARG_PARSER.add_argument(
    "--port", type=int, default=DEFAULT_PORT, help="Server port (default: %(default)s)"
)
_ARG_PARSER.add_argument(
    "--server-name",
    type=str,
    default=DEFAULT_SERVER_NAME,
    help="Server hostname (default: %(default)s)",
)
_ARG_PARSER.add_argument(
    "--share", action="store_true", help="Create a public Gradio share link"
)
_ARG_PARSER.add_argument(
    "--open", action="store_true", help="Open the browser automatically"
)
_ARG_PARSER.add_argument(
    "--client", action="store_true", help="Enable client mode (mounts realtime API)"
)
_args, _ = _ARG_PARSER.parse_known_args()
client_mode = _args.client
_has_share = _args.share
_has_open = _args.open

# This installation holds a personal voice and training assets. Remote avatar
# integration needs a separate authenticated synthesis interface.
if _has_share or _args.server_name not in ("127.0.0.1", "localhost", "::1"):
    raise RuntimeError("本地 个人声线工作台仅开放本机访问。远程接入请使用独立、带认证的合成接口。")
sys.path.insert(0, str(pathlib.Path(now_dir).parent / "tools"))
from workbench_health import health as workbench_health

# Set up logging
logging.getLogger("uvicorn").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Suppress ConnectionResetError on Windows when a remote peer forcibly closes the
# connection during asyncio shutdown (WinError 10054 / ProactorBasePipeTransport).
if sys.platform == "win32":
    import asyncio.proactor_events as _pe

    _orig_ccl = _pe._ProactorBasePipeTransport._call_connection_lost

    def _ccl_patched(self, exc):
        try:
            _orig_ccl(self, exc)
        except ConnectionResetError:
            pass

    _pe._ProactorBasePipeTransport._call_connection_lost = _ccl_patched

# detect gradio
GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6

# Zluda hijack
import rvc.lib.zluda

# Import Tabs
from assets.app_shell import build_workspace, create_theme, stylesheet
from tabs.inference.inference import inference_tab
from tabs.cover.cover import cover_tab
from tabs.train.train import train_tab
from tabs.extra.extra import extra_tab
from tabs.report.report import report_tab
from tabs.download.download import download_tab
from tabs.settings.settings import settings_tab
from tabs.tensorboard.tensorboard import tensorboard_tab
from tabs.terminal.terminal import TERMINAL_CSS, terminal_tab

# Run prerequisites
from core import run_prerequisites_script

run_prerequisites_script(
    pretraineds_hifigan=True,
    models=True,
    exe=True,
)

# Initialize i18n
from assets.i18n.i18n import I18nAuto

i18n = I18nAuto()

# Start Discord presence if enabled
from tabs.settings.sections.presence import load_config_presence

if load_config_presence():
    from assets.discord_presence import RPCManager

    RPCManager.start_presence()

# Check installation
import assets.installation_checker as installation_checker

installation_checker.check_installation()

# Load theme
import assets.themes.loadThemes as loadThemes

my_applio = (
    create_theme()
    if loadThemes.read_current_theme() in ("Applio", "ParityError/Interstellar")
    else loadThemes.load_theme() or create_theme()
)
app_css = stylesheet() + TERMINAL_CSS

# Define Gradio interface
with gr.Blocks(
    title="AI 翻唱",
    **(
        {
            "theme": my_applio,
            "css": app_css,
            "js": (
                (
                    "() => {\n"
                    + pathlib.Path(
                        os.path.join(now_dir, "tabs", "realtime", "main.js")
                    ).read_text()
                    + "\n}"
                )
                if client_mode
                else None
            ),
        }
        if not GRADIO_6
        else {}
    ),
) as Applio:
    build_workspace(
        {
            "cover": cover_tab,
            "inference": inference_tab,
            "models": download_tab,
            "training": train_tab,
            "audio": extra_tab,
            "settings": settings_tab,
            "report": report_tab,
            "tensorboard": tensorboard_tab,
            "terminal": terminal_tab,
        },
        i18n, app=Applio,
    )


def launch_gradio(server_name: str, server_port: int) -> None:
    app, _, _ = Applio.launch(
        favicon_path="assets/ui/studio-mark.svg",
        share=_has_share,
        inbrowser=_has_open,
        server_name=server_name,
        server_port=server_port,
        prevent_thread_lock=True,
        allowed_paths=["logs", str(pathlib.Path(now_dir).parent / "outputs" / "covers")],
        **(
            {
                "theme": my_applio,
                "css": app_css,
                "js": (
                    pathlib.Path(
                        os.path.join(now_dir, "tabs", "realtime", "main.js")
                    ).read_text()
                    if client_mode
                    else None
                ),
            }
            if GRADIO_6
            else {}
        ),
    )

    @app.get("/studio-health")
    def studio_health():
        return workbench_health()

    # Mount TensorBoard proxy so it's accessible from any origin
    from rvc.lib.tools.launch_tensorboard import get_tb_url
    import httpx
    from fastapi import Request, Response

    @app.api_route(
        "/tensorboard/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    )
    @app.api_route(
        "/tensorboard",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    )
    async def tb_proxy(request: Request, path: str = ""):
        tb_url = get_tb_url()
        if not tb_url:
            return Response("TensorBoard not started", status_code=503)
        url = f"{tb_url.rstrip('/')}/{path}"
        if request.url.query:
            url = f"{url}?{request.url.query}"
        async with httpx.AsyncClient() as client:
            resp = await client.request(
                method=request.method,
                url=url,
                headers={
                    k: v
                    for k, v in request.headers.items()
                    if k.lower() not in ["host"]
                },
                content=await request.body(),
            )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )

    if client_mode:
        import time
        from rvc.realtime.client import app as fastapi_app

        app.mount("/api", fastapi_app)

        while True:
            time.sleep(5)

    Applio.block_thread()


if __name__ == "__main__":
    port = _args.port
    server = _args.server_name

    for _ in range(MAX_PORT_ATTEMPTS):
        try:
            launch_gradio(server, port)
            break
        except OSError:
            print(
                f"Failed to launch on port {port}, trying again on port {port - 1}..."
            )
            port -= 1
        except Exception as error:
            print(f"An error occurred launching Gradio: {error}")
            break
