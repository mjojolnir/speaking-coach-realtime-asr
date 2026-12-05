"""Entry point for the Local Real-Time English Speaking Coach (Gradio PWA)."""

import os
import socket
from pathlib import Path

from page import CUSTOM_CSS, build_app as _build_page_app, build_theme
from page.controller import CoachController as _BaseCoachController
from src.asr_engine import RealtimeASREngine
from src.feedback import get_last_session, load_sessions, save_session

ICON_PATH = Path("assets/icon.png")

PWA_HEAD = """
<meta name="theme-color" content="#f6efe2" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#14100c" media="(prefers-color-scheme: dark)">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Speaking Coach">
<link rel="apple-touch-icon" href="/pwa_icon/192">
"""


class CoachController(_BaseCoachController):
    """Bound to app-level symbols so QA-01 monkey-patches work transparently."""

    def __init__(self):
        super().__init__(
            engine_cls=RealtimeASREngine,
            load_sessions_fn=load_sessions,
            save_session_fn=save_session,
            get_last_session_fn=get_last_session,
        )


def build_app():
    return _build_page_app(controller=CoachController())


def _resolve_server_port(host: str = "127.0.0.1", preferred: int = 7860, max_tries: int = 10) -> int:
    env_port = os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        return int(env_port)

    for port in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex((host, port)) != 0:
                if port != preferred:
                    print(f"[UI] Port {preferred} is in use; switching to http://{host}:{port}")
                return port
    return preferred


if __name__ == "__main__":
    host = "127.0.0.1"
    port = _resolve_server_port(host=host, preferred=7860)
    app = build_app()
    app.launch(
        server_name=host,
        server_port=port,
        inbrowser=True,
        pwa=True,
        favicon_path=str(ICON_PATH) if ICON_PATH.exists() else None,
        footer_links=["settings"],
        theme=build_theme(),
        css=CUSTOM_CSS,
        head=PWA_HEAD,
    )
