"""GLB -> GLB coding-agent harness backed by OpenCode CLI (OpenRouter or Ollama).

Interface contract:
    input.glb + prompt  ──▶  OpenCode CLI + Python (brush_agent / build123d / trimesh)  ──▶  output.glb

Providers:
    - ``openrouter``: any model on OpenRouter (default ``https://openrouter.ai/api/v1``, or a
      custom metered proxy URL such as Brush's runtime proxy).
    - ``ollama``: any local model served by Ollama (default ``http://localhost:11434/v1``).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from .glb import inspect_glb, is_valid_glb

Provider = Literal["openrouter", "ollama"]
Backend = Literal["opencode", "native"]

DEFAULT_OPENROUTER_MODEL = "google/gemini-4-neon"
DEFAULT_OLLAMA_MODEL = "bonsai-2:27b"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"

AGENTS_MD = """# Brush GLB -> GLB Coding Agent Workspace

You are a 3D geometry coding agent. Your job is to read `./input.glb`, fulfill the user's request by writing and running short Python scripts, and save the final result as a valid binary GLB file at `./output.glb`.

## Hard output contract
- **Output file**: Always write your final triangulated binary GLB to `./output.glb` (right-handed, **+Y up**, units in meters).
- **Vertex colors only (NO UV image textures)**: Brush renders per-vertex RGB colors (`COLOR_0`) only. UV textures and PBR image maps are discarded on upload — color all geometry with vertex colors and model visual detail as real geometry.
- **Keep scripts compact and iterative**: Inspect `./input.glb` first, ship a clean working `./output.glb` early, render a preview to check your work, then refine.

## Python libraries available
1. **`brush_agent` (`import brush_agent as ba`)** — built specifically for Brush GLB workflows (uses +Z up internally and converts to/from Brush +Y up automatically):
   - `ba.inspect_glb("input.glb")` — vertex/face counts, metric bounds, median color.
   - `ba.load_glb_points("input.glb")` — `(xyz, rgb_linear)` arrays in Z-up meters.
   - `ba.fastpass.run_glb("input.glb", "output.glb", report_path="scene.json")` — deterministic <1 s room + furniture baseline (`RoomFrame`, walls, floor/ceiling, furniture boxes).
   - `ba.ransac_lines(xy, n_lines=5, tol=0.1)` & `ba.RoomFrame.from_wall(...)` — fit clean room coordinates to noisy scans.
   - `ba.MeshBuilder()` — crisp vertex-colored primitives (`box`, `obox`, `bar`, `cyl`, `ring`, `disc`, `quad`, `grid_quad`, `tiled_floor`, `slats`), `MeshBuilder.from_glb("input.glb", frame)` + `delete_where(...)` for in-place edits, and `b.write_glb("output.glb", frame)` to export a valid Brush GLB.
   - `ba.srgb(r, g, b)` — convert 0–255 sRGB colors to linear floats for `MeshBuilder`.
   - `ba.render_preview("output.glb", "preview.png")` — fast 2×2 multi-view orthographic preview PNG (plan, isometric, front, side) so you can visually inspect your result.
2. **`build123d` (if installed in this Python environment)** — Python B-rep CAD library (https://build123d.readthedocs.io/en/latest/) for precision mechanical parts, furniture profiles, fillets, chamfers, boolean cuts, lofts, revolves, sweeps, and shells:
   - Author shapes in Z-up meters (or millimeters with `scale_factor=0.001`) and merge them straight into `MeshBuilder` with `b.add_build123d(part, ba.srgb(r, g, b), offset=(x, y, z))`.
   - Check availability with `python -c "import build123d"` before using; fall back to `ba.MeshBuilder` / `numpy` / `trimesh` if not installed.
3. **`numpy`, `trimesh`, `PIL` (`Pillow`)** — general mesh processing, decimation, math, and image utilities.

## Recommended workflow
1. Run `python -c "import json, brush_agent as ba; print(json.dumps(ba.inspect_glb('input.glb'), indent=2))"` to understand the input mesh.
2. Only if `./input.glb` is a noisy multi-thousand-vertex room scan AND the user asks to clean up/reconstruct a room, you may run `ba.fastpass.run_glb('input.glb', 'fastpass.glb', report_path='scene.json')` as a baseline. Do **not** run `fastpass` on clean single-object edits or targeted geometry changes.
3. Write a clean Python build script (`build.py`) using `ba.MeshBuilder` (and `build123d` where precision CAD features like fillets, cutouts, or curved profiles help) that writes `./output.glb`.
4. Verify `./output.glb` with `ba.inspect_glb('output.glb')` and `ba.is_valid_glb('output.glb')` before finishing.
"""


@dataclass
class HarnessConfig:
    """Configuration for driving OpenCode CLI on a GLB -> GLB task."""

    provider: Provider = "openrouter"
    model: str | None = None
    openrouter_api_key: str | None = None
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    ollama_base_url: str | None = None
    opencode_bin: str = "opencode"
    timeout_seconds: int = 600
    workdir: Path | None = None
    keep_workdir: bool = False
    extra_instructions: str | None = None
    python_executable: str | None = None
    reasoning_effort: str | None = None  # e.g. "none", "low", "medium", "high"
    backend: Backend = "opencode"
    vision: bool = False
    max_turns: int = 5
    temperature: float = 0.1
    enabled_tools: list[str] | None = None  # None = default full brush_agent toolset; [] = base Python + uv only
    reference_images: list[str] = field(default_factory=list)
    interior_views: bool = False
    target_score: float = 82.0

    @property
    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return DEFAULT_OPENROUTER_MODEL if self.provider == "openrouter" else DEFAULT_OLLAMA_MODEL

    @property
    def resolved_ollama_base_url(self) -> str:
        if self.ollama_base_url:
            base = self.ollama_base_url.rstrip("/")
        else:
            host = (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
            if not host.startswith(("http://", "https://")):
                host = f"http://{host}"
            base = host
        return base if base.endswith("/v1") else f"{base}/v1"

    @property
    def resolved_openrouter_api_key(self) -> str:
        return (self.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()

    @property
    def model_spec(self) -> str:
        model = self.resolved_model
        prefix = f"{self.provider}/"
        return model if model.startswith(prefix) else f"{prefix}{model}"


@dataclass
class RunResult:
    """Outcome of a single GLB -> GLB agent run."""

    success: bool
    output_glb: Path | None
    reply: str
    stats: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    workdir: Path | None = None
    returncode: int = 0
    stderr: str = ""
    error: str | None = None


def build_opencode_config(cfg: HarnessConfig) -> dict[str, Any]:
    """Generate an ``opencode.json`` config dict for OpenRouter or local Ollama."""
    model_id = cfg.resolved_model
    prefix = f"{cfg.provider}/"
    if model_id.startswith(prefix):
        model_id = model_id[len(prefix) :]

    model_entry: dict[str, Any] = {
        "name": model_id,
        "tool_call": True,
        "limit": {"context": 32768, "output": 8192},
    }
    if cfg.reasoning_effort:
        model_entry["options"] = {"reasoningEffort": cfg.reasoning_effort}

    if cfg.provider == "openrouter":
        provider_cfg: dict[str, Any] = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "OpenRouter",
            "options": {
                "baseURL": cfg.openrouter_base_url.rstrip("/"),
                "apiKey": "{env:OPENROUTER_API_KEY}",
                "headers": {
                    "HTTP-Referer": "https://brush-reality-capture.com",
                    "X-Title": "brush-agent",
                },
            },
            "models": {model_id: model_entry},
        }
    elif cfg.provider == "ollama":
        provider_cfg = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Ollama (Local)",
            "options": {
                "baseURL": cfg.resolved_ollama_base_url,
                "apiKey": "ollama",
            },
            "models": {model_id: model_entry},
        }
    else:
        raise ValueError(f"Unsupported provider: {cfg.provider!r} (expected 'openrouter' or 'ollama')")

    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"{cfg.provider}/{model_id}",
        "provider": {
            cfg.provider: provider_cfg,
        },
        "permission": {
            "edit": "allow",
            "bash": "allow",
        },
    }


def _parse_opencode_event(ev: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract (assistant_text, error_text) from an OpenCode ``--format json`` event."""
    ev_type = str(ev.get("type") or "").lower()
    if ev_type in {"text", "message", "assistant"}:
        part = ev.get("part") if isinstance(ev.get("part"), dict) else ev
        text = part.get("text") or part.get("content") or part.get("delta")
        if isinstance(text, str) and text:
            return text, None
    elif ev_type == "error":
        err = ev.get("error") or ev.get("message") or ""
        if isinstance(err, dict):
            err = err.get("message") or json.dumps(err, ensure_ascii=False)
        if isinstance(err, str) and err.strip():
            return None, err.strip()
    return None, None


def _build_agents_md(cfg: HarnessConfig, input_stats: dict[str, Any]) -> str:
    sections = [AGENTS_MD.strip()]
    if cfg.python_executable:
        sections.append(f"## Python executable\nUse `{cfg.python_executable}` to run Python scripts in this workspace.")
    sections.append(
        "## Input GLB summary (`./input.glb`)\n```json\n"
        + json.dumps(input_stats, indent=2)
        + "\n```"
    )
    if cfg.extra_instructions:
        sections.append(f"## Additional instructions\n{cfg.extra_instructions.strip()}")
    return "\n\n".join(sections) + "\n"


def run_glb_agent(
    input_glb: str | Path,
    output_glb: str | Path,
    prompt: str,
    *,
    config: HarnessConfig | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Run the GLB -> GLB coding agent (OpenCode or native loop) and write ``output_glb``."""
    cfg = config or HarnessConfig()
    if cfg.backend == "native":
        from .native_harness import run_native_glb_agent

        return run_native_glb_agent(input_glb, output_glb, prompt, config=cfg, on_event=on_event)

    src = Path(input_glb).resolve()
    dst = Path(output_glb).resolve()

    if not src.is_file():
        raise FileNotFoundError(f"Input GLB not found: {src}")
    if not is_valid_glb(src):
        raise ValueError(f"Input file is not a valid binary GLB: {src}")
    if cfg.provider == "openrouter" and not cfg.resolved_openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is required when provider='openrouter'")

    opencode_path = shutil.which(cfg.opencode_bin)
    if opencode_path is None:
        raise FileNotFoundError(
            f"OpenCode CLI binary {cfg.opencode_bin!r} was not found on PATH. "
            "Install it from https://opencode.ai (e.g. `npm install -g opencode-ai` or `curl -fsSL https://opencode.ai/install | bash`)."
        )

    owns_workdir = cfg.workdir is None
    if cfg.workdir is not None:
        workdir = Path(cfg.workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="brush-agent-"))

    try:
        ws_input = workdir / "input.glb"
        ws_output = workdir / "output.glb"
        shutil.copy2(src, ws_input)
        if ws_output.exists():
            ws_output.unlink()

        input_stats = inspect_glb(ws_input)
        (workdir / "opencode.json").write_text(json.dumps(build_opencode_config(cfg), indent=2) + "\n", encoding="utf-8")
        (workdir / "AGENTS.md").write_text(_build_agents_md(cfg, input_stats), encoding="utf-8")

        env = dict(os.environ)
        env["OPENCODE_CONFIG"] = str(workdir / "opencode.json")
        # Isolate OpenCode state/cache inside workdir so sandboxed/CI runs don't need ~/.local write access.
        oc_state = workdir / ".opencode-state"
        oc_state.mkdir(parents=True, exist_ok=True)
        env.setdefault("XDG_DATA_HOME", str(oc_state / "data"))
        env.setdefault("XDG_CACHE_HOME", str(oc_state / "cache"))
        env.setdefault("XDG_CONFIG_HOME", str(oc_state / "config"))
        env.setdefault("XDG_STATE_HOME", str(oc_state / "state"))
        env["MPLBACKEND"] = "Agg"
        env["NO_COLOR"] = "1"
        if cfg.provider == "openrouter":
            env["OPENROUTER_API_KEY"] = cfg.resolved_openrouter_api_key
        # Ensure `python` inside the agent's shell resolves directly to the active Python environment.
        py_exe = Path(cfg.python_executable) if cfg.python_executable else Path(sys.executable)
        py_dir = str(py_exe.parent)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{py_dir}{os.pathsep}{existing_path}" if existing_path else py_dir
        # Make sure the repo's brush_agent package is importable by scripts run inside the workspace.
        pkg_root = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root

        # Collapse whitespace to a single line so Windows .cmd wrappers never truncate the prompt at newlines.
        clean_prompt = " ".join(prompt.split())
        full_prompt = (
            f"Input mesh: ./input.glb ({input_stats['vertices']:,} vertices, {input_stats['faces']:,} faces). "
            f"Write the resulting binary GLB to ./output.glb. "
            f"User request: {clean_prompt}"
        )

        cmd = [
            opencode_path,
            "run",
            "--auto",
            "--model",
            cfg.model_spec,
            "--format",
            "json",
            full_prompt,
        ]

        events: list[dict[str, Any]] = []
        reply_chunks: list[str] = []
        plain_chunks: list[str] = []
        errors: list[str] = []
        timed_out = {"flag": False}

        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def _on_timeout() -> None:
            timed_out["flag"] = True
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(cfg.timeout_seconds, _on_timeout)
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    plain_chunks.append(line)
                    continue
                if not isinstance(ev, dict):
                    continue
                events.append(ev)
                if on_event is not None:
                    on_event(ev)
                text, err = _parse_opencode_event(ev)
                if text:
                    reply_chunks.append(text)
                if err:
                    errors.append(err)
            returncode = proc.wait(timeout=max(5, cfg.timeout_seconds))
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        except subprocess.TimeoutExpired:
            timed_out["flag"] = True
            proc.kill()
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        finally:
            timer.cancel()

        if timed_out["flag"]:
            return RunResult(
                success=False,
                output_glb=None,
                reply="".join(reply_chunks).strip(),
                events=events,
                workdir=workdir if (cfg.keep_workdir or not owns_workdir) else None,
                returncode=-1,
                stderr=stderr_text,
                error=f"OpenCode agent timed out after {cfg.timeout_seconds}s",
            )

        reply = "".join(reply_chunks).strip() or "\n".join(plain_chunks).strip()

        if ws_output.is_file() and is_valid_glb(ws_output):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(ws_output, tmp_dst)
            tmp_dst.replace(dst)
            out_stats = inspect_glb(dst)
            return RunResult(
                success=returncode == 0,
                output_glb=dst,
                reply=reply,
                stats=out_stats,
                events=events,
                workdir=workdir if (cfg.keep_workdir or not owns_workdir) else None,
                returncode=returncode,
                stderr=stderr_text,
                error="; ".join(errors) if (returncode != 0 and errors) else None,
            )

        err_msg = (
            "; ".join(errors)
            or stderr_text.strip()[-600:]
            or (f"OpenCode exited with code {returncode}" if returncode != 0 else "Agent finished without writing a valid output.glb")
        )
        return RunResult(
            success=False,
            output_glb=None,
            reply=reply,
            events=events,
            workdir=workdir if (cfg.keep_workdir or not owns_workdir) else None,
            returncode=returncode,
            stderr=stderr_text,
            error=err_msg,
        )
    finally:
        if owns_workdir and not cfg.keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
