"""Entry point for Parla: Local Real-Time English Speaking Coach (Gradio PWA)."""

import os
import socket
from pathlib import Path

from page import CUSTOM_CSS, build_app as _build_page_app, build_theme
from page.controller import CoachController as _BaseCoachController
from src.asr_engine import RealtimeASREngine
from src.feedback import get_last_session, load_sessions, save_session

LOGO_CANDIDATES = (Path("assets/logo.webp"), Path("assets/logo.png"), Path("assets/icon.png"))


def _resolve_favicon() -> str | None:
    for path in LOGO_CANDIDATES:
        if path.exists():
            return str(path)
    return None

PWA_HEAD = """
<meta name="theme-color" content="#f6efe2" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#14100c" media="(prefers-color-scheme: dark)">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Parla">
<link rel="apple-touch-icon" href="/pwa_icon/192">
<script>
(() => {
  if (window.__scClientInit) return;
  window.__scClientInit = true;

  const STORAGE_KEY = "sc-theme";
  let audioCtx = null;
  let lastSessionSeq = null;
  let firedWarn = false;
  let firedDone = false;

  function detectDark() {
    return (
      document.documentElement.classList.contains("dark") ||
      (document.body && document.body.classList.contains("dark"))
    );
  }

  function syncThemeButtons(isDark) {
    const pressed = isDark ? "true" : "false";
    const title = isDark ? "Switch to light theme" : "Switch to dark theme";
    const text = isDark ? "Light" : "Dark";
    document.querySelectorAll("[data-sc-theme-toggle]").forEach((btn) => {
      if (btn.getAttribute("aria-pressed") !== pressed) {
        btn.setAttribute("aria-pressed", pressed);
      }
      if (btn.getAttribute("title") !== title) {
        btn.setAttribute("title", title);
      }
      const label = btn.querySelector(".sc-theme-label");
      if (label && label.textContent !== text) {
        label.textContent = text;
      }
    });
  }

  function applyTheme(isDark, persist) {
    document.documentElement.classList.toggle("dark", isDark);
    if (document.body) {
      document.body.classList.toggle("dark", isDark);
    }
    syncThemeButtons(isDark);
    if (persist) {
      try {
        localStorage.setItem(STORAGE_KEY, isDark ? "dark" : "light");
      } catch (_) {}
    }
  }

  function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem(STORAGE_KEY);
    } catch (_) {}
    if (saved === "dark" || saved === "light") {
      applyTheme(saved === "dark", false);
    } else {
      const prefersDark =
        detectDark() ||
        (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
      applyTheme(prefersDark, false);
    }
  }

  function ensureAudioContext() {
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) return null;
    if (!audioCtx) {
      try {
        audioCtx = new AudioCtor();
      } catch (_) {
        return null;
      }
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
    return audioCtx;
  }

  function playTone(freq, startOffset, duration, gainPeak) {
    const ctx = ensureAudioContext();
    if (!ctx) return;
    const now = ctx.currentTime + startOffset;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(gainPeak, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + duration + 0.02);
  }

  function checkTimerCue() {
    const shell = document.querySelector(".sc-status-shell[data-timer-cue]");
    if (!shell) return;
    const cue = shell.getAttribute("data-timer-cue");
    const enabled = shell.getAttribute("data-chime-enabled") === "1";
    const seq = shell.getAttribute("data-session-seq") || "0";

    if (seq !== lastSessionSeq || cue === "idle") {
      lastSessionSeq = seq;
      firedWarn = false;
      firedDone = false;
      return;
    }
    if (!enabled) return;

    if (cue === "warn" && !firedWarn) {
      firedWarn = true;
      playTone(523.25, 0.0, 0.28, 0.075);
    } else if (cue === "done" && !firedDone) {
      firedDone = true;
      firedWarn = true;
      playTone(523.25, 0.0, 0.24, 0.08);
      playTone(659.25, 0.16, 0.36, 0.085);
    }
  }

  document.addEventListener("click", (ev) => {
    const path = ev.composedPath ? ev.composedPath() : [ev.target];
    for (const node of path) {
      if (node && node.nodeType === 1 && node.hasAttribute && node.hasAttribute("data-sc-theme-toggle")) {
        ev.preventDefault();
        applyTheme(!detectDark(), true);
        return;
      }
    }
    // Unlock Web Audio on user interaction (e.g., Start Practice click)
    ensureAudioContext();
  });

  function startObservers() {
    initTheme();
    const body = document.body;
    if (!body) return;

    let rafScheduled = false;
    const scheduleSync = () => {
      if (rafScheduled) return;
      rafScheduled = true;
      window.requestAnimationFrame(() => {
        rafScheduled = false;
        syncThemeButtons(detectDark());
        checkTimerCue();
      });
    };

    const domObserver = new MutationObserver(scheduleSync);
    domObserver.observe(body, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] });
    scheduleSync();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", startObservers);
  } else {
    startObservers();
  }
})();
</script>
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
        favicon_path=_resolve_favicon(),
        footer_links=["settings"],
        theme=build_theme(),
        css=CUSTOM_CSS,
        head=PWA_HEAD,
    )
