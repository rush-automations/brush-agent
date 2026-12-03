"""Lean, multimodal, self-verifying native Python GLB -> GLB agent harness.

Designed specifically for local Ollama models (such as Prism ML's ``bonsai-2``) as well as
OpenRouter models:
  - ~750-token high-signal system prompt (vs ~13K tokens in general coding CLIs)
  - Direct control over Ollama serving parameters (``reasoning_effort``, ``temperature``,
    ``num_ctx``) and localhost proxy bypass
  - Pre-computed scene & connected-component analysis injected on Turn 1
  - Fenced ```python``` code-as-action execution with automatic traceback repair
  - Automatic post-run GLB verification (exact bounds, component breakdown, and optional
    2x2 orthographic preview PNG fed back to vision-capable models like ``bonsai-2``)
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .glb import inspect_components, inspect_glb, inspect_point_cloud, is_valid_glb, render_preview

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)

NATIVE_SYSTEM_PROMPT = """You are a precise 3D geometry coding agent. You read `./input.glb` and write `./output.glb` using Python and `brush_agent`.

## Coordinate & Color Contract
- `brush_agent` (`import brush_agent as ba`) operates in right-handed **+Z up** meters (`x` = width/right, `y` = depth, `z` = height above floor).
- `b.write_glb("output.glb")` automatically converts +Z up to Brush's +Y up binary GLB with sRGB vertex colors (`COLOR_0`).
- **Vertex colors ONLY** (no UV textures). Always pass colors via `ba.srgb(r, g, b)` with 0-255 integers.

## `brush_agent` API Quick Reference
- `b = ba.MeshBuilder()` — start an **empty** mesh (USE THIS when replacing, resizing, or duplicating the input object so the old input geometry is NOT left behind!).
- `b = ba.MeshBuilder.from_glb("input.glb")` — load existing `input.glb` in Z-up meters (USE THIS ONLY when asked to **keep** existing geometry like a floor/wall while removing clutter or adding furniture).
- `b.delete_box(x0, y0, z0, x1, y1, z1, pad=0.01)` — delete only vertices inside a specific Z-up bounding box (use exact `bounds_z_up` from `components` so you never clip walls/floors!).
- `b.transform_box(x0, y0, z0, x1, y1, z1, translate=(dx,dy,dz), rotate_z_deg=0, scale_xyz=(sx,sy,sz), color=None)` — move, rotate around XY center, scale around bottom-center, and/or recolor an existing sub-object in place!
- `b.duplicate_box(x0, y0, z0, x1, y1, z1, translate=(dx,dy,dz), rotate_z_deg=0, scale_xyz=(1,1,1), color=None)` — duplicate an existing sub-object with offset/rotation/color.
- `b.delete_where(lambda x, y, z: ...)` — delete vertices matching a Z-up predicate.
- `b.box(x0, y0, z0, x1, y1, z1, ba.srgb(r, g, b))` — sharp axis-aligned box (best for architectural walls, floors, slabs, or when exact box geometry is requested).
- `b.rounded_box(x0, y0, z0, x1, y1, z1, r=0.03, color=...)` — **smooth beveled/rounded box** (prefer this over `box` for cushions, tabletops, sofa seats, armrests, pillows, electronics, and furniture!).
- `b.sphere(center, r, color, seg=24, rings=16, scale_xyz=(1,1,1))` — smooth sphere / ellipsoid (globes, lamps, foliage, knobs, organic domes).
- `b.capsule(a, b, r, color, seg=20)` — cylinder with hemispherical endcaps (rounded legs, handles, bars, armrests).
- `b.lathe(profile_rz, center=(x,y,z), color=..., seg=32)` — **smooth surface of revolution** from `[(radius, z), ...]` pairs (vases, bowls, mugs, lamp shades, ceramic planters, turned wooden legs, stools, bottles).
- `b.tube(points, radius, color, seg=16, closed=False)` — **smooth swept curved tube** along any 3D polyline `[(x,y,z), ...]` (bent tubular chair frames, swan-neck lamps, faucets, handles, archways, stems, railings).
- `b.loft(sections, color)` — smooth lofted surface connecting 3D cross-section rings (sculpted chair backs, curved shells, organic shapes).
- `b.torus(center, normal, r_major, r_minor, color, seg=32, tube_seg=16)` — smooth torus/ring.
- `b.obox(center, ax, ay, az, hx, hy, hz, color)` — oriented box.
- `b.cyl(a, b, r, color, seg=24, r2=None)` — cylinder or tapered cone frustum from 3D point `a` to `b`.
- `b.bar(a, b, width, depth, color)` — rectangular bar from 3D point `a` to `b`.
- `b.ring(center, normal, r_in, r_out, depth, color)` — flat annulus/ring.
- `b.disc(center, normal, r, color)` — single-sided disc.
- `b.quad(corners, color)` — polygon from 3+ corners.
- `b.tiled_floor(x0, x1, y0, y1, tile=(1.2, 0.6), color=...)` — tiled floor.
- `b.slats(start, end, at, z0, z1, along="x", facing=-1, pitch=0.08, radius=0.025, color=...)` — vertical half-round wood slats (`start`, `end`, `at`, `z0`, `z1` are **floats**, e.g. `b.slats(-1.4, 1.4, 0.0, 0.0, 2.4, along="x", facing=-1, pitch=0.08, radius=0.025, color=ba.srgb(184, 120, 60))`).
- `b.add_build123d(part, color, offset=(x, y, z), scale_factor=1.0)` — tessellate a `build123d` B-rep shape if installed.
- `b.write_glb("output.glb")` — export final GLB.

## Visual craft & realism
- Unless the user explicitly asks for simple cubes/boxes or exact box coordinates, **avoid blocky primitive stacks** when creating objects or furniture: use `rounded_box`, `lathe`, `tube`, `sphere`, `capsule`, `loft`, `torus`, and high-segment `cyl(..., seg=28)` with realistic proportions, beveled edges, curved silhouettes, and subtle multi-tone vertex colors across distinct parts (frame, cushions, trim, hardware, accents).
- `ba.slice_clusters(xyz, z0, z1)` — returns connected XY bounding-box clusters (`x0, x1, y0, y1, z0, z1, count`) within any height band `[z0, z1]` of a point cloud (`xyz, rgb = ba.load_glb_points("input.glb")`). Use this (or the pre-computed `height_slices` in the input JSON) to reconstruct ANY 3D object from a point cloud (legs, cushions, shelves, lamp base/stem/shade) with exact measured bounds and zero NumPy indexing bugs!
- `ba.fastpass.run_glb("input.glb", "output.glb", report_path="scene.json")` — room reconstruction **ONLY** when `is_room_scale: true` AND the user asks to clean up a room scan.
- `scene, b = ba.fastpass.build_room_builder("input.glb")` — use **ONLY** when `is_room_scale: true` AND the user wants to clean up a room scan AND add furniture aligned to the walls (`scene.extent` gives `(x0, x1, y0, y1)` in room coords, export via `b.write_glb("output.glb", frame=scene.room_frame)`). **NEVER** call `fastpass` on single objects (chairs, tables, lamps, shelves, sofas) or clean edits.

## How to respond
- Always output a single complete, self-contained ```python``` code block that writes `./output.glb` right away (even on Turn 1 — you already have the full bounds, components, and height-slice clusters in the input JSON!).
- Keep scripts short, clean, and exact to every requested dimension, coordinate, and RGB color.
- After execution, you will receive the exact bounds, component list, and color summary of `./output.glb` (and optionally a 2x2 preview image).
- If every number and requirement matches the user request, reply with `DONE` followed by a 1-sentence summary (with NO code block).
- If anything is off, output a corrected ```python``` block.
"""


def _extract_python_code(text: str) -> str | None:
    matches = _PY_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    matches = _ANY_BLOCK_RE.findall(text)
    if matches:
        candidate = matches[-1].strip()
        if "import " in candidate or "write_glb" in candidate or "MeshBuilder" in candidate:
            return candidate
    return None


def _encode_image_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if "openrouter.ai" in url:
        headers["HTTP-Referer"] = "https://brush-reality-capture.com"
        headers["X-Title"] = "brush-agent"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

    # Bypass system HTTP_PROXY for localhost/127.0.0.1 (crucial for local Ollama inside sandboxes)
    host = (urlparse(url).hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()

    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _format_scene_report(glb_path: Path, label: str, *, include_slices: bool = True) -> str:
    stats = inspect_glb(glb_path)
    comps = inspect_components(glb_path, max_components=12)
    payload: dict[str, Any] = {
        "file": label,
        "vertices": stats["vertices"],
        "faces": stats["faces"],
        "bounds_z_up": stats["bounds_z_up"],
        "size_m": stats["size_m"],
        "median_rgb_srgb": stats.get("median_rgb_srgb"),
    }
    if comps:
        payload["components"] = comps
    elif include_slices and stats["vertices"] >= 500:
        pc = inspect_point_cloud(glb_path, n_slices=8)
        payload["point_cloud_profile"] = pc
        if pc.get("is_room_scale"):
            payload["room_scan_hint"] = (
                "Room-scale noisy point cloud detected; if asked to clean up a room scan, use "
                "ba.fastpass.run_glb('input.glb', 'output.glb') or ba.fastpass.build_room_builder('input.glb')."
            )
    return json.dumps(payload, indent=2)


def run_native_glb_agent(
    input_glb: str | Path,
    output_glb: str | Path,
    prompt: str,
    *,
    config: Any,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> Any:
    """Run the lean native Python GLB -> GLB coding loop against Ollama or OpenRouter."""
    from .harness import RunResult

    src = Path(input_glb).resolve()
    dst = Path(output_glb).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input GLB not found: {src}")
    if not is_valid_glb(src):
        raise ValueError(f"Input file is not a valid binary GLB: {src}")

    if config.provider == "openrouter":
        api_key = config.resolved_openrouter_api_key
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required when provider='openrouter'")
        base_url = config.openrouter_base_url
    elif config.provider == "ollama":
        api_key = "ollama"
        base_url = config.resolved_ollama_base_url
    else:
        raise ValueError(f"Unsupported provider: {config.provider!r}")

    model_id = config.resolved_model
    prefix = f"{config.provider}/"
    if model_id.startswith(prefix):
        model_id = model_id[len(prefix) :]

    owns_workdir = config.workdir is None
    if config.workdir is not None:
        workdir = Path(config.workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="brush-native-"))

    py_exe = str(Path(config.python_executable) if config.python_executable else Path(sys.executable))
    pkg_root = str(Path(__file__).resolve().parent.parent)
    sub_env = dict(os.environ)
    existing_pp = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
    sub_env["MPLBACKEND"] = "Agg"

    events: list[dict[str, Any]] = []
    last_reply = ""
    last_error: str | None = None
    max_turns = max(1, int(getattr(config, "max_turns", 5)))
    use_vision = bool(getattr(config, "vision", False))
    temperature = float(getattr(config, "temperature", 0.1))

    try:
        ws_input = workdir / "input.glb"
        ws_output = workdir / "output.glb"
        shutil.copy2(src, ws_input)
        if ws_output.exists():
            ws_output.unlink()

        in_report = _format_scene_report(ws_input, "./input.glb")
        sys_prompt = NATIVE_SYSTEM_PROMPT
        if config.extra_instructions:
            sys_prompt += "\n\n## Additional instructions\n" + config.extra_instructions.strip()

        user_text = (
            f"## Input mesh (`./input.glb`)\n```json\n{in_report}\n```\n\n"
            f"## User request\n{prompt.strip()}\n\n"
            "Write a complete ```python``` script that produces `./output.glb`."
        )
        first_user_content: Any = user_text
        if use_vision:
            in_prev = workdir / "input_preview.png"
            render_preview(ws_input, in_prev, size=256)
            first_user_content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": _encode_image_data_url(in_prev)}},
            ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": first_user_content},
        ]

        for turn in range(1, max_turns + 1):
            try:
                resp = _chat_completion(
                    base_url,
                    api_key,
                    model_id,
                    messages,
                    temperature=temperature,
                    max_tokens=4096,
                    reasoning_effort=config.reasoning_effort,
                    timeout=min(config.timeout_seconds, 180),
                )
            except Exception as exc:
                last_error = f"LLM request failed on turn {turn}: {exc}"
                ev = {"type": "error", "turn": turn, "error": last_error}
                events.append(ev)
                if on_event:
                    on_event(ev)
                break

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "").strip()
            last_reply = content
            messages.append({"role": "assistant", "content": content})

            ev = {
                "type": "assistant",
                "turn": turn,
                "content": content[:500],
                "usage": resp.get("usage"),
            }
            events.append(ev)
            if on_event:
                on_event(ev)

            code = _extract_python_code(content)
            if code is None:
                if ws_output.is_file() and is_valid_glb(ws_output):
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": "No ```python``` code block was found and `./output.glb` does not exist yet. Output a complete ```python``` script that writes `./output.glb`.",
                    }
                )
                continue

            script_path = workdir / f"step_{turn}.py"
            script_path.write_text(code + "\n", encoding="utf-8")
            proc = subprocess.run(
                [py_exe, str(script_path)],
                cwd=str(workdir),
                env=sub_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=min(60, config.timeout_seconds),
            )

            exec_ev = {
                "type": "exec",
                "turn": turn,
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip()[:400],
                "stderr": proc.stderr.strip()[:400],
            }
            events.append(exec_ev)
            if on_event:
                on_event(exec_ev)

            if proc.returncode != 0:
                last_error = proc.stderr.strip()[-600:] or f"Script exited with code {proc.returncode}"
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your script failed (exit {proc.returncode}):\n```\n{last_error}\n```\n"
                            "Fix the error and output the corrected complete ```python``` script."
                        ),
                    }
                )
                continue

            if not ws_output.is_file() or not is_valid_glb(ws_output):
                last_error = "Script ran with exit 0 but did not write a valid ./output.glb"
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your script succeeded (stdout: {proc.stdout.strip()[:300]}), but `./output.glb` was not created or is invalid. "
                            "Make sure to call `b.write_glb('output.glb')` and output the corrected ```python``` script."
                        ),
                    }
                )
                continue

            # Valid output.glb written! Feed exact verification report (+ optional visual preview) back.
            last_error = None
            out_report = _format_scene_report(ws_output, "./output.glb")
            if turn >= max_turns:
                break

            verify_text = (
                f"Script succeeded and wrote a valid `./output.glb`.\n\n"
                f"## Output verification (`./output.glb`)\n```json\n{out_report}\n```\n\n"
                "Carefully verify every dimension, Z-up coordinate, component count, and RGB color against the user request. "
                "If everything matches, reply with `DONE` and a 1-sentence summary (no code block). "
                "If anything is wrong or missing, output a corrected ```python``` script."
            )
            verify_content: Any = verify_text
            if use_vision:
                out_prev = workdir / f"output_preview_{turn}.png"
                render_preview(ws_output, out_prev, size=256)
                verify_content = [
                    {"type": "text", "text": verify_text},
                    {"type": "image_url", "image_url": {"url": _encode_image_data_url(out_prev)}},
                ]
            messages.append({"role": "user", "content": verify_content})

        if ws_output.is_file() and is_valid_glb(ws_output):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(ws_output, tmp_dst)
            tmp_dst.replace(dst)
            out_stats = inspect_glb(dst)
            return RunResult(
                success=True,
                output_glb=dst,
                reply=last_reply,
                stats=out_stats,
                events=events,
                workdir=workdir if (config.keep_workdir or not owns_workdir) else None,
                returncode=0,
                error=None,
            )

        return RunResult(
            success=False,
            output_glb=None,
            reply=last_reply,
            events=events,
            workdir=workdir if (config.keep_workdir or not owns_workdir) else None,
            returncode=1,
            error=last_error or "Agent finished without writing a valid output.glb",
        )
    finally:
        if owns_workdir and not config.keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
