"""Controlled fixed-model harness sweep on bonsai-2:27b (RTX 4070 SUPER).

Holds the model 100% constant (ollama/bonsai-2:27b, reasoning_effort=none, t=0.0)
and varies ONLY the harness toolset & prompt configuration across two industry-standard
benchmarks:
  - MeshCoder Protocol (DeskLamp, LargeShelf, Sofa):
      1. bare_python     : enabled_tools=[] (pure Python + trimesh, no brush_agent)
      2. builder_only    : enabled_tools=["mesh_builder"] (no Turn-1 height_slices / slice_clusters)
      3. lean_native     : enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"]
      4. full_modifiers  : enabled_tools=["mesh_builder", "edit_ops", "modifiers", "scene_inspect", "fastpass"]
  - 3DCodeBench Official (CoffeeTable, SimpleDesk, LargeShelf):
      1. bare_python     : enabled_tools=[] (pure Python + trimesh)
      2. lean_native     : enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"]
      3. full_modifiers  : enabled_tools=["mesh_builder", "edit_ops", "modifiers", "scene_inspect", "fastpass"]
      4. lean_vision     : enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"] + vision=True
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from brush_agent.bench import score_glb
from brush_agent.harness import HarnessConfig, run_glb_agent


EXT = Path(__file__).resolve().parent.parent / ".brush-bench-cache" / "external"
SWEEP_DIR = EXT / "harness_sweep"
SWEEP_DIR.mkdir(parents=True, exist_ok=True)


def load_suite_map(path: Path) -> dict[str, dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {t["id"]: t for t in d["tasks"]}


def run_config(
    bench_name: str,
    cfg_name: str,
    suite_map: dict[str, dict],
    task_ids: list[str],
    *,
    enabled_tools: list[str],
    vision: bool = False,
    timeout: int = 120,
) -> dict:
    out_dir = SWEEP_DIR / f"{bench_name}_{cfg_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.is_file():
        print(f"[SKIP] {bench_name}/{cfg_name} already exists", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print(f"\n=== {bench_name} | {cfg_name} | tools={enabled_tools} | vision={vision} ===", flush=True)
    results = []
    t_suite0 = time.monotonic()

    for tid in task_ids:
        t = suite_map[tid]
        out_glb = out_dir / f"{tid}.glb"
        prompt = t["prompt"]
        # For bare_python on MeshCoder, strip brush_agent-specific hint so trimesh/numpy is fair
        if not enabled_tools and bench_name == "meshcoder":
            obj_name = tid.replace("meshcoder_", "")
            prompt = (
                f"input.glb is an unstructured 3D point cloud of a {obj_name}. "
                "Analyze the vertex coordinates in input.glb using trimesh and numpy "
                "(slice height bands and bounding boxes), then reconstruct it as a clean, "
                "structured, multi-part 3D mesh exported to ./output.glb matching its exact "
                "dimensions, proportions, parts, and position."
            )

        cfg = HarnessConfig(
            provider="ollama",
            model="bonsai-2:27b",
            backend="native",
            reasoning_effort="none",
            temperature=0.0,
            timeout_seconds=timeout,
            vision=vision,
            enabled_tools=enabled_tools,
        )
        t0 = time.monotonic()
        res = run_glb_agent(t["input_glb"], out_glb, prompt, config=cfg)
        dt = time.monotonic() - t0
        sc = score_glb(
            out_glb,
            t["target_glb"],
            task_id=tid,
            category=t["category"],
            tau=float(t["tau"]),
            elapsed_s=dt,
        )
        if not res.success and not sc.valid and res.error:
            sc.error = res.error
        print(f"  {tid:28s} valid={str(sc.valid):5s} score={sc.score:5.1f} ch={sc.chamfer_m:6.4f} t={dt:5.1f}s err={str(sc.error)[:60]}", flush=True)
        results.append(asdict(sc))

    total_t = time.monotonic() - t_suite0
    mean_sc = sum(r["score"] for r in results) / len(results)
    payload = {
        "benchmark": bench_name,
        "config": cfg_name,
        "model": "bonsai-2:27b",
        "enabled_tools": enabled_tools,
        "vision": vision,
        "mean_score": round(mean_sc, 2),
        "total_elapsed_s": round(total_t, 2),
        "tasks": results,
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"=== DONE {bench_name}/{cfg_name}: mean={mean_sc:.2f} | time={total_t:.1f}s ===", flush=True)
    return payload


def main() -> None:
    mc_map = load_suite_map(EXT / "suite_meshcoder.json")
    cb_map = load_suite_map(EXT / "suite_3dcodebench.json")

    mc_tasks = ["meshcoder_desklamp", "meshcoder_largeshelf", "meshcoder_sofa"]
    cb_tasks = ["3dcodebench_coffeetable", "3dcodebench_simpledesk", "3dcodebench_largeshelf"]

    # MeshCoder 5-harness sweep on bonsai-2:27b
    run_config("meshcoder", "bare_python", mc_map, mc_tasks, enabled_tools=[])
    run_config("meshcoder", "builder_only", mc_map, mc_tasks, enabled_tools=["mesh_builder"])
    run_config("meshcoder", "lean_native", mc_map, mc_tasks, enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"])
    run_config("meshcoder", "full_modifiers", mc_map, mc_tasks, enabled_tools=["mesh_builder", "edit_ops", "modifiers", "scene_inspect", "fastpass"])
    run_config("meshcoder", "lean_vision", mc_map, mc_tasks, enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"], vision=True)

    # 3DCodeBench 5-harness sweep on bonsai-2:27b
    run_config("3dcodebench", "bare_python", cb_map, cb_tasks, enabled_tools=[])
    run_config("3dcodebench", "builder_only", cb_map, cb_tasks, enabled_tools=["mesh_builder"])
    run_config("3dcodebench", "lean_native", cb_map, cb_tasks, enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"])
    run_config("3dcodebench", "full_modifiers", cb_map, cb_tasks, enabled_tools=["mesh_builder", "edit_ops", "modifiers", "scene_inspect", "fastpass"])
    run_config("3dcodebench", "lean_vision", cb_map, cb_tasks, enabled_tools=["mesh_builder", "edit_ops", "scene_inspect"], vision=True)


if __name__ == "__main__":
    main()
