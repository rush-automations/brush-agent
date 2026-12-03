"""Local HTTP server for the mini Brush Studio demo inside brush-agent.

Serves the built ``studio/dist`` web app (using ``brush-3d``'s ``brush-wasm`` + ``@brush/web-editor``)
and provides clean local API endpoints to run ``brush-agent`` (Ollama or OpenRouter) and ``fastpass``
against the active 3D scene without touching production Brush.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from .builder import MeshBuilder, srgb
from .fastpass import FastPassConfig, run_glb as fastpass_run_glb
from .frame import RoomFrame
from .glb import glb_to_ply_bytes, inspect_glb, read_glb, write_glb, write_ply_bytes
from .harness import DEFAULT_OLLAMA_MODEL, DEFAULT_OPENROUTER_MODEL, HarnessConfig, run_glb_agent

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIST_DIR = REPO_ROOT / "studio" / "dist"


@dataclass
class _RunRecord:
    id: str
    status: str = "running"  # running | completed | failed
    prompt: str = ""
    provider: str = "ollama"
    model: str = DEFAULT_OLLAMA_MODEL
    events: list[dict[str, Any]] = field(default_factory=list)
    reply: str = ""
    stats: dict[str, Any] | None = None
    ply_b64: str | None = None
    glb_b64: str | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "prompt": self.prompt,
            "provider": self.provider,
            "model": self.model,
            "events": self.events[-40:],
            "reply": self.reply,
            "stats": self.stats,
            "ply_b64": self.ply_b64 if self.status == "completed" else None,
            "glb_b64": self.glb_b64 if self.status == "completed" else None,
            "error": self.error,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 2),
        }


def _list_ollama_models() -> list[str]:
    host = (os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{host}/api/tags", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(m["name"]) for m in (data.get("models") or []) if m.get("name")]
    except Exception:
        return []


def _build_preset_ply(preset_id: str) -> bytes:
    """Generate starter demo scenes directly as Brush Y-up binary PLY bytes."""
    if preset_id == "empty_room":
        b = MeshBuilder()
        b.box(-2.5, -2.5, -0.05, 2.5, 2.5, 0.0, srgb(208, 198, 184))
        b.box(-2.5, 2.5, 0.0, 2.5, 2.68, 2.8, srgb(232, 229, 224))
        b.box(-2.68, -2.5, 0.0, -2.5, 2.5, 2.8, srgb(222, 219, 214))
        v, f, c = b.to_arrays()
        return write_ply_bytes(v, f, c, from_z_up=True, colors_linear=True)

    if preset_id == "cluttered_room":
        b = MeshBuilder()
        b.box(-2.0, -2.0, -0.05, 2.0, 0.0, 0.0, srgb(210, 200, 185))
        b.box(-2.0, 0.0, 0.0, 2.0, 0.2, 2.6, srgb(230, 228, 224))
        b.box(-0.7, -1.3, 0.7, -0.2, -0.8, 1.3, srgb(220, 70, 70))
        b.box(0.4, -1.5, 1.1, 0.9, -1.0, 1.7, srgb(70, 200, 90))
        b.box(-0.2, -0.7, 1.6, 0.3, -0.3, 2.0, srgb(70, 110, 220))
        v, f, c = b.to_arrays()
        return write_ply_bytes(v, f, c, from_z_up=True, colors_linear=True)

    if preset_id == "noisy_scan":
        from .bench import sample_surface

        rng = np.random.default_rng(42)
        frame = RoomFrame((0.0, 0.0), 20.0, 0.0)
        b = MeshBuilder()
        W, D, H = 5.5, 4.5, 2.8
        b.box(-W / 2, -D / 2, -0.05, W / 2, D / 2, 0.0, srgb(185, 175, 160))
        b.box(-W / 2, D / 2, 0, W / 2, D / 2 + 0.1, H, srgb(210, 208, 202))
        b.box(-W / 2 - 0.1, -D / 2, 0, -W / 2, D / 2, H, srgb(200, 198, 194))
        b.box(-0.8, -0.4, 0.0, 0.8, 0.4, 0.75, srgb(160, 115, 72))
        with tempfile.TemporaryDirectory(prefix="brush-preset-") as tmp:
            p = Path(tmp) / "clean.glb"
            b.write_glb(p, frame=frame)
            m = read_glb(p, to_z_up=True)
        pts, cols = sample_surface(m, n_samples=9000, seed=7)
        noisy = pts + rng.normal(0.0, 0.025, pts.shape)
        floaters = rng.uniform(-7.0, 7.0, (180, 3))
        all_p = np.vstack([noisy, floaters])
        all_c = np.vstack([cols, np.full((180, 3), 0.5)])
        n3 = (len(all_p) // 3) * 3
        tris = np.arange(n3, dtype=np.int32).reshape(-1, 3)
        return write_ply_bytes(all_p[:n3], tris, all_c[:n3], from_z_up=True, colors_linear=True)

    # Default: unit_cube
    b = MeshBuilder()
    b.box(-0.5, -0.5, 0.0, 0.5, 0.5, 1.0, srgb(185, 185, 185))
    v, f, c = b.to_arrays()
    return write_ply_bytes(v, f, c, from_z_up=True, colors_linear=True)


PRESETS = [
    {"id": "empty_room", "name": "Corner Room", "description": "Clean 5x5m floor with two walls — ready to furnish"},
    {"id": "cluttered_room", "name": "Cluttered Room", "description": "Floor & back wall with floating colored clutter cubes"},
    {"id": "noisy_scan", "name": "Noisy Rotated Scan", "description": "Jittered 20-deg rotated scan with floaters for cleanup"},
    {"id": "unit_cube", "name": "1m Starter Cube", "description": "Simple cube for from-scratch generation or sculpting"},
]


class StudioState:
    def __init__(self, dist_dir: Path = DEFAULT_DIST_DIR) -> None:
        self.dist_dir = dist_dir
        self.runs: dict[str, _RunRecord] = {}
        self._lock = threading.Lock()

    def start_run(self, payload: dict[str, Any]) -> _RunRecord:
        glb_b64 = str(payload.get("glb_base64") or "")
        prompt = str(payload.get("prompt") or "").strip()
        if not glb_b64:
            raise ValueError("Missing glb_base64 in request body")
        if not prompt:
            raise ValueError("Missing prompt in request body")

        provider = str(payload.get("provider") or "ollama")
        if provider not in ("ollama", "openrouter"):
            raise ValueError(f"Unsupported provider: {provider}")
        model = str(payload.get("model") or (DEFAULT_OLLAMA_MODEL if provider == "ollama" else DEFAULT_OPENROUTER_MODEL))
        backend = str(payload.get("backend") or "native")
        if backend not in ("native", "opencode"):
            backend = "native"
        reasoning_effort = payload.get("reasoning_effort")
        if reasoning_effort in ("", "default"):
            reasoning_effort = None
        vision = bool(payload.get("vision", False))
        api_key = str(payload.get("api_key") or "").strip() or None

        raw_glb = base64.b64decode(glb_b64)
        run_id = uuid.uuid4().hex[:12]
        rec = _RunRecord(id=run_id, prompt=prompt, provider=provider, model=model)
        with self._lock:
            self.runs[run_id] = rec

        def _worker() -> None:
            with tempfile.TemporaryDirectory(prefix=f"brush-studio-{run_id}-") as tmp:
                in_path = Path(tmp) / "input.glb"
                out_path = Path(tmp) / "output.glb"
                in_path.write_bytes(raw_glb)

                def _on_event(ev: dict[str, Any]) -> None:
                    with self._lock:
                        rec.events.append(ev)

                try:
                    cfg = HarnessConfig(
                        provider=provider,  # type: ignore[arg-type]
                        model=model,
                        openrouter_api_key=api_key,
                        backend=backend,  # type: ignore[arg-type]
                        reasoning_effort=reasoning_effort,
                        vision=vision,
                        temperature=0.0,
                        max_turns=4,
                        timeout_seconds=180,
                    )
                    res = run_glb_agent(in_path, out_path, prompt, config=cfg, on_event=_on_event)
                    with self._lock:
                        rec.reply = res.reply
                        rec.stats = res.stats
                        if res.success and out_path.is_file():
                            rec.glb_b64 = base64.b64encode(out_path.read_bytes()).decode("ascii")
                            rec.ply_b64 = base64.b64encode(glb_to_ply_bytes(out_path)).decode("ascii")
                            rec.status = "completed"
                        else:
                            rec.status = "failed"
                            rec.error = res.error or "Agent failed to produce a valid GLB"
                        rec.finished_at = time.time()
                except Exception as exc:
                    with self._lock:
                        rec.status = "failed"
                        rec.error = str(exc)
                        rec.finished_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return rec

    def get_run(self, run_id: str) -> _RunRecord | None:
        with self._lock:
            return self.runs.get(run_id)


def make_handler(state: StudioState) -> type[BaseHTTPRequestHandler]:
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep console clean

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                models = _list_ollama_models()
                self._send_json(
                    {
                        "ok": True,
                        "ollama_models": models,
                        "default_ollama_model": DEFAULT_OLLAMA_MODEL if DEFAULT_OLLAMA_MODEL in models else (models[0] if models else DEFAULT_OLLAMA_MODEL),
                        "has_openrouter_key": bool((os.environ.get("OPENROUTER_API_KEY") or "").strip()),
                        "default_openrouter_model": DEFAULT_OPENROUTER_MODEL,
                    }
                )
                return

            if path == "/api/presets":
                self._send_json({"presets": PRESETS})
                return

            if path.startswith("/api/presets/") and path.endswith(".ply"):
                pid = path[len("/api/presets/") : -len(".ply")]
                self._send_bytes(_build_preset_ply(pid), "application/octet-stream")
                return

            if path.startswith("/api/agent/runs/"):
                run_id = path[len("/api/agent/runs/") :].strip("/")
                rec = state.get_run(run_id)
                if rec is None:
                    self._send_json({"error": "Run not found"}, status=404)
                    return
                self._send_json(rec.to_dict())
                return

            # Serve built static studio files
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            candidate = (state.dist_dir / rel).resolve()
            try:
                candidate.relative_to(state.dist_dir.resolve())
            except ValueError:
                self._send_json({"error": "Forbidden"}, status=403)
                return
            if not candidate.is_file():
                fallback = state.dist_dir / "index.html"
                if fallback.is_file():
                    candidate = fallback
                else:
                    self._send_json(
                        {"error": "Studio frontend not built yet. Run `cd studio && bun install && bun run build`."},
                        status=404,
                    )
                    return
            mime, _ = mimetypes.guess_type(str(candidate))
            if candidate.suffix == ".wasm":
                mime = "application/wasm"
            elif candidate.suffix == ".js":
                mime = "application/javascript; charset=utf-8"
            self._send_bytes(candidate.read_bytes(), mime or "application/octet-stream")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"

            if path == "/api/convert/glb-to-ply":
                with tempfile.TemporaryDirectory(prefix="brush-conv-") as tmp:
                    p = Path(tmp) / "in.glb"
                    p.write_bytes(raw)
                    ply = glb_to_ply_bytes(p)
                self._send_bytes(ply, "application/octet-stream")
                return

            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return

            if path == "/api/agent/run":
                try:
                    rec = state.start_run(body)
                    self._send_json(rec.to_dict(), status=202)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/fastpass":
                glb_b64 = str(body.get("glb_base64") or "")
                if not glb_b64:
                    self._send_json({"error": "Missing glb_base64"}, status=400)
                    return
                try:
                    with tempfile.TemporaryDirectory(prefix="brush-fp-") as tmp:
                        in_p = Path(tmp) / "in.glb"
                        out_p = Path(tmp) / "out.glb"
                        in_p.write_bytes(base64.b64decode(glb_b64))
                        scene = fastpass_run_glb(in_p, out_p, cfg=FastPassConfig(use_photos=False))
                        stats = inspect_glb(out_p)
                        ply_b64 = base64.b64encode(glb_to_ply_bytes(out_p)).decode("ascii")
                    self._send_json({"stats": stats, "ply_b64": ply_b64, "notes": scene.notes})
                except Exception as exc:
                    self._send_json({"error": f"Fast Pass requires a dense room scan: {exc}"}, status=422)
                return

            self._send_json({"error": "Not found"}, status=404)

    return StudioHandler


def _network_urls(host: str, port: int) -> list[str]:
    """Return local, LAN, and Tailscale URLs when binding to 0.0.0.0 (or just the bound host)."""
    if host not in ("0.0.0.0", "::"):
        return [f"http://{host}:{port}"]

    urls: list[str] = [f"http://127.0.0.1:{port}"]
    seen: set[str] = {"127.0.0.1"}

    # Check Tailscale CLI if available (gives exact 100.x.y.z IPv4 and MagicDNS name)
    ts_bin = shutil.which("tailscale")
    if ts_bin:
        try:
            ts_ip = subprocess.run([ts_bin, "ip", "-4"], capture_output=True, text=True, timeout=3).stdout.strip().splitlines()
            for ip in ts_ip:
                ip = ip.strip()
                if ip and ip not in seen:
                    seen.add(ip)
                    urls.append(f"http://{ip}:{port}  (Tailscale)")
        except Exception:
            pass

    # Discover local non-loopback IPv4 addresses (including 100.64.0.0/10 CGNAT/Tailscale)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip in seen or ip.startswith("127.") or ip.startswith("169.254."):
                continue
            seen.add(ip)
            addr = ipaddress.ip_address(ip)
            tag = " (Tailscale)" if addr in ipaddress.ip_network("100.64.0.0/10") else " (LAN)"
            urls.append(f"http://{ip}:{port}{tag}")
    except Exception:
        pass

    return urls


def serve_studio(host: str = "127.0.0.1", port: int = 8765, dist_dir: Path | None = None) -> None:
    state = StudioState(dist_dir=dist_dir or DEFAULT_DIST_DIR)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print("Brush Agent Studio running at:", flush=True)
    for url in _network_urls(host, port):
        print(f"  {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
