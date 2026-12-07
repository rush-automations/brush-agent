"""Command-line interface for brush-agent (GLB -> GLB coding agent)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .bench import run_benchmark
from .fastpass import FastPassConfig, run_glb as run_fastpass_glb
from .glb import inspect_glb, render_preview
from .harness import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    HarnessConfig,
    run_glb_agent,
)


def _cmd_chat(args: argparse.Namespace) -> int:
    from .terminal import run_chat

    return run_chat(args)


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = HarnessConfig(
        provider=args.provider,
        model=args.model,
        openrouter_api_key=args.api_key,
        openrouter_base_url=args.openrouter_url,
        ollama_base_url=args.ollama_url,
        opencode_bin=args.opencode_bin,
        timeout_seconds=args.timeout,
        workdir=Path(args.workdir) if args.workdir else None,
        keep_workdir=args.keep_workdir,
        python_executable=sys.executable,
        reasoning_effort=args.reasoning_effort,
        backend=args.backend,
        vision=args.vision,
        max_turns=args.max_turns,
        temperature=args.temperature,
    )

    def _on_event(ev: dict) -> None:
        if args.verbose:
            print(json.dumps(ev, ensure_ascii=False), file=sys.stderr, flush=True)

    result = run_glb_agent(args.input_glb, args.output_glb, args.prompt, config=cfg, on_event=_on_event)
    if args.json:
        payload = {
            "success": result.success,
            "output_glb": str(result.output_glb) if result.output_glb else None,
            "stats": result.stats,
            "reply": result.reply,
            "error": result.error,
            "returncode": result.returncode,
            "workdir": str(result.workdir) if result.workdir else None,
        }
        print(json.dumps(payload, indent=2))
    else:
        if result.reply:
            print(result.reply)
        if result.stats:
            print(
                f"Wrote {result.output_glb} ({result.stats['vertices']:,} vertices, {result.stats['faces']:,} triangles)",
                file=sys.stderr,
            )
        if not result.success and result.error:
            print(f"Error: {result.error}", file=sys.stderr)
    return 0 if result.success else 1


def _cmd_fastpass(args: argparse.Namespace) -> int:
    cfg = FastPassConfig(use_photos=False, surface_res=args.res)
    scene = run_fastpass_glb(args.input_glb, args.output_glb, cfg=cfg, report_path=args.report, dry_run=args.dry_run)
    print(scene.to_json())
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_glb(args.input_glb)
    if args.preview:
        info["preview"] = render_preview(args.input_glb, args.preview)
    print(json.dumps(info, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    task_filter = set(args.tasks) if args.tasks else None
    report = run_benchmark(
        args.suite,
        provider=args.provider,
        model=args.model,
        openrouter_api_key=args.api_key,
        openrouter_base_url=args.openrouter_url,
        ollama_base_url=args.ollama_url,
        opencode_bin=args.opencode_bin,
        timeout_seconds=args.timeout,
        reasoning_effort=args.reasoning_effort,
        backend=args.backend,
        vision=args.vision,
        max_turns=args.max_turns,
        temperature=args.temperature,
        task_filter=task_filter,
        work_root=args.work_root,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.to_json() + "\n", encoding="utf-8")
    print(report.to_json() if args.json else report.to_markdown())
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    from .studio_server import serve_studio

    host = "0.0.0.0" if args.network else args.host
    serve_studio(host=host, port=args.port)
    return 0


def _cmd_gen3d_setup(args: argparse.Namespace) -> int:
    from .gen3d import DEFAULT_GEN3D_VENV, setup_gen3d_env

    venv_dir = Path(args.venv_dir) if args.venv_dir else DEFAULT_GEN3D_VENV
    setup_gen3d_env(venv_dir=venv_dir)
    return 0


def _cmd_gen3d(args: argparse.Namespace) -> int:
    from .gen3d import Gen3DConfig, generate_3d_asset

    cfg = Gen3DConfig(
        steps=args.steps,
        octree_resolution=args.octree_res,
        seed=args.seed,
    )
    out = generate_3d_asset(
        args.prompt,
        args.output_glb,
        height_m=args.height,
        reference_image=args.image,
        config=cfg,
        on_status=lambda m: print(f"[gen3d] {m}", flush=True),
    )
    print(json.dumps(inspect_glb(out), indent=2))
    return 0


def _cmd_visual_bench(args: argparse.Namespace) -> int:
    from .visual_bench import run_visual_benchmark

    enabled_tools = None
    if args.tools is not None:
        enabled_tools = [] if args.tools == ["none"] else list(args.tools)
    report = run_visual_benchmark(
        mode=args.mode,
        model=args.model,
        enabled_tools=enabled_tools,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        api_key=args.api_key,
        task_filter=args.tasks,
        out_dir=args.out_dir,
        reasoning_effort=args.reasoning_effort,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report.to_json() + "\n", encoding="utf-8")
    print(report.to_json() if args.json else report.to_markdown())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brush-agent",
        description="Brush 3D coding agent with local Ollama, MCP, and GLB editing tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Sign in to Brush in your browser and verify the MCP connection.")
    setup_mode = p_setup.add_mutually_exclusive_group()
    setup_mode.add_argument("--reauth", action="store_true", help="Clear saved Brush login and sign in again.")
    setup_mode.add_argument("--logout", action="store_true", help="Clear saved Brush login and exit.")
    p_setup.set_defaults(func=_cmd_chat)

    p_chat = sub.add_parser("chat", help="Start a terminal coding session using local Ollama and Lean Native with vision.")
    p_chat.add_argument("prompt", nargs="?", help="Run a single request and exit (default: interactive chat)")
    p_chat.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help=f"Ollama tool-capable model (default: {DEFAULT_OLLAMA_MODEL})")
    p_chat.add_argument("--ollama-url", help="Ollama base URL (default: OLLAMA_HOST or localhost:11434)")
    p_chat.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True, help="Enable visual feedback (default: on)")
    p_chat.add_argument("--max-turns", type=int, default=5, help="Max geometry code/verify turns for edit_glb (default: 5)")
    p_chat.add_argument("--target-score", type=float, default=82.0, help="Target visual verification score before stopping early (default: 82.0)")
    p_chat.add_argument("--brush", action=argparse.BooleanOptionalAction, default=None,
                        help="Connect to hosted Brush MCP (default without a config). Use --no-brush for local coding.")
    p_chat.add_argument("--mcp-config", type=Path, help="MCP servers JSON file (default: ~/.brush-agent/mcp.json if present)")
    p_chat.set_defaults(func=_cmd_chat)

    p_run = sub.add_parser("run", help="Run the OpenCode coding agent on an input GLB to produce an output GLB.")
    p_run.add_argument("input_glb", help="Path to the input .glb file")
    p_run.add_argument("output_glb", help="Path to write the output .glb file")
    p_run.add_argument("prompt", help="Instruction describing how to clean up, edit, or augment the GLB")
    p_run.add_argument(
        "--provider",
        choices=("openrouter", "ollama"),
        default="openrouter",
        help="Model provider (default: openrouter)",
    )
    p_run.add_argument(
        "--model",
        default=None,
        help=f"Model ID (defaults: {DEFAULT_OPENROUTER_MODEL} for openrouter, {DEFAULT_OLLAMA_MODEL} for ollama)",
    )
    p_run.add_argument("--api-key", default=None, help="OpenRouter API key (defaults to OPENROUTER_API_KEY env var)")
    p_run.add_argument(
        "--openrouter-url",
        default=DEFAULT_OPENROUTER_BASE_URL,
        help=f"OpenRouter-compatible base URL (default: {DEFAULT_OPENROUTER_BASE_URL})",
    )
    p_run.add_argument(
        "--ollama-url",
        default=None,
        help="Ollama OpenAI-compatible base URL (defaults to OLLAMA_HOST or http://localhost:11434/v1)",
    )
    p_run.add_argument("--opencode-bin", default="opencode", help="Path or name of the opencode CLI binary")
    p_run.add_argument("--timeout", type=int, default=600, help="Agent execution timeout in seconds (default: 600)")
    p_run.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning effort passed to provider (e.g. 'none', 'low', 'medium', 'high')",
    )
    p_run.add_argument(
        "--backend",
        choices=("native", "opencode"),
        default="native",
        help="Agent harness backend: 'native' (lean Python loop) or 'opencode' (OpenCode CLI)",
    )
    p_run.add_argument("--vision", action="store_true", help="Attach 2x2 preview PNGs in native backend")
    p_run.add_argument("--max-turns", type=int, default=5, help="Max code/verify turns in native backend (default: 5)")
    p_run.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature in native backend")
    p_run.add_argument("--workdir", default=None, help="Persistent workspace directory (default: temporary directory)")
    p_run.add_argument("--keep-workdir", action="store_true", help="Keep temporary workspace directory after exit")
    p_run.add_argument("--json", action="store_true", help="Print structured JSON result to stdout")
    p_run.add_argument("--verbose", action="store_true", help="Stream OpenCode JSON events to stderr")
    p_run.set_defaults(func=_cmd_run)

    p_fp = sub.add_parser("fastpass", help="Run deterministic no-LLM GLB -> GLB room fast pass.")
    p_fp.add_argument("input_glb", help="Path to the input .glb file")
    p_fp.add_argument("output_glb", help="Path to write the output .glb file")
    p_fp.add_argument("--report", default=None, help="Optional path to save scene JSON report")
    p_fp.add_argument("--res", type=float, default=0.08, help="Surface grid spacing in meters (default: 0.08)")
    p_fp.add_argument("--dry-run", action="store_true", help="Analyze only; do not write output GLB")
    p_fp.set_defaults(func=_cmd_fastpass)

    p_ins = sub.add_parser("inspect", help="Print summary stats for a GLB file and optionally render a 2x2 preview PNG.")
    p_ins.add_argument("input_glb", help="Path to the .glb file")
    p_ins.add_argument("--preview", default=None, help="Optional path to write a 2x2 multi-view preview PNG")
    p_ins.set_defaults(func=_cmd_inspect)

    p_bench = sub.add_parser("bench", help="Run a GLB -> GLB benchmark suite and print scored results.")
    p_bench.add_argument(
        "--suite",
        default="brush-core",
        help="Built-in suite name ('brush-core') or path to a custom suite.json manifest (default: brush-core)",
    )
    p_bench.add_argument(
        "--provider",
        choices=("ollama", "openrouter", "fastpass"),
        default="ollama",
        help="Backend to evaluate (default: ollama)",
    )
    p_bench.add_argument("--model", default=None, help="Model ID for ollama or openrouter")
    p_bench.add_argument("--api-key", default=None, help="OpenRouter API key (defaults to OPENROUTER_API_KEY)")
    p_bench.add_argument("--openrouter-url", default=DEFAULT_OPENROUTER_BASE_URL, help="OpenRouter-compatible base URL")
    p_bench.add_argument("--ollama-url", default=None, help="Ollama base URL (defaults to OLLAMA_HOST or localhost:11434)")
    p_bench.add_argument("--opencode-bin", default="opencode", help="Path or name of the opencode CLI binary")
    p_bench.add_argument("--timeout", type=int, default=300, help="Per-task timeout in seconds (default: 300)")
    p_bench.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning effort passed to provider (e.g. 'none', 'low', 'medium', 'high')",
    )
    p_bench.add_argument(
        "--backend",
        choices=("native", "opencode"),
        default="native",
        help="Agent harness backend: 'native' (lean Python loop) or 'opencode' (OpenCode CLI)",
    )
    p_bench.add_argument("--vision", action="store_true", help="Attach 2x2 preview PNGs in native backend")
    p_bench.add_argument("--max-turns", type=int, default=5, help="Max code/verify turns in native backend (default: 5)")
    p_bench.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature in native backend")
    p_bench.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task IDs to run")
    p_bench.add_argument("--work-root", default=None, help="Directory for cached benchmark files and predicted GLBs")
    p_bench.add_argument("--out", default=None, help="Optional path to write full JSON benchmark report")
    p_bench.add_argument("--json", action="store_true", help="Print JSON instead of a Markdown table")
    p_bench.set_defaults(func=_cmd_bench)

    p_studio = sub.add_parser("studio", help="Launch the local mini Brush Studio web demo backed by brush-3d and brush-agent.")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 or --network for Tailscale/LAN)")
    p_studio.add_argument("--network", action="store_true", help="Bind to 0.0.0.0 so other devices on Tailscale or LAN can connect")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_studio.set_defaults(func=_cmd_studio)

    p_g3s = sub.add_parser("gen3d-setup", help="Install isolated PyTorch CUDA + Hunyuan3D-2mini venv for local 3D generation.")
    p_g3s.add_argument("--venv-dir", default=None, help="Target venv directory (default: ~/.brush-agent/gen3d-venv)")
    p_g3s.set_defaults(func=_cmd_gen3d_setup)

    p_g3 = sub.add_parser("gen3d", help="Generate a Brush-ready vertex-colored GLB locally (auto-unloads Ollama VRAM first).")
    p_g3.add_argument("output_glb", help="Path to write the generated .glb file")
    p_g3.add_argument("prompt", help="Text description of the 3D object to generate")
    p_g3.add_argument("--height", type=float, default=None, help="Optional target height in meters")
    p_g3.add_argument("--image", default=None, help="Optional reference image PNG/JPG (skips Text->Image phase)")
    p_g3.add_argument("--steps", type=int, default=24, help="Hunyuan3D-2mini diffusion steps (default: 24)")
    p_g3.add_argument("--octree-res", type=int, default=256, help="Marching cubes octree resolution (default: 256)")
    p_g3.add_argument("--seed", type=int, default=42, help="Random seed")
    p_g3.set_defaults(func=_cmd_gen3d)

    p_vb = sub.add_parser("visual-bench", help="Run T3Bench-mini open-ended visual shape benchmark with GPTEval3D-style VLM judge.")
    p_vb.add_argument("--mode", choices=("ollama", "openrouter", "gen3d"), default="ollama", help="Generator mode (default: ollama)")
    p_vb.add_argument("--model", default=None, help="Generator LLM model ID (for ollama/openrouter mode)")
    p_vb.add_argument("--tools", nargs="*", default=None, help="Enabled harness tools (pass 'none' for base Python+uv only)")
    p_vb.add_argument("--judge-provider", choices=("ollama", "openrouter"), default="ollama", help="VLM judge provider (default: ollama)")
    p_vb.add_argument("--judge-model", default=DEFAULT_OLLAMA_MODEL, help="VLM judge model ID (default: bonsai-2:27b)")
    p_vb.add_argument("--api-key", default=None, help="OpenRouter API key (or OPENROUTER_API_KEY env var)")
    p_vb.add_argument("--reasoning-effort", default="none", help="Reasoning effort for generator LLM (default: none)")
    p_vb.add_argument("--tasks", nargs="*", default=None, help="Subset of task IDs (e.g. t3_oak_tree t3_ceramic_vase)")
    p_vb.add_argument("--out-dir", default=None, help="Directory to save generated GLBs and 6-view render sheets")
    p_vb.add_argument("--out", default=None, help="Optional path to save JSON report")
    p_vb.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    p_vb.set_defaults(func=_cmd_visual_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
