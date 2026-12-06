"""Run industry-standard 3D-code benchmarks (MeshCoder protocol & 3DCodeBench official)
across multiple local Ollama models that fit 100% in RTX 4070 SUPER (12 GB VRAM).

Models evaluated (all 100% GPU resident on 12 GB VRAM):
  - bonsai-2:27b       (8.3 GB, 1.58-bit ternary, Prism ML)
  - bonsai-2-32k (9b)  (3.2 GB, 1.58-bit ternary, Prism ML)
  - qwen2.5-coder:14b  (9.0 GB, Q4_K_M dense coding model, Alibaba)
  - qwen2.5-coder:7b   (4.7 GB, Q4_K_M dense coding model, Alibaba)
  - mimo-v2.6:latest   (6.6 GB, Xiaomi MiMo)

Also runs an OpenCode CLI vs. Native Harness ablation on MeshCoder tasks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from brush_agent.bench import run_benchmark


EXT_DIR = Path(__file__).resolve().parent.parent / ".brush-bench-cache" / "external"
SUITE_MESHCODER = EXT_DIR / "suite_meshcoder.json"
SUITE_3DCODEBENCH = EXT_DIR / "suite_3dcodebench.json"


def run_one(
    label: str,
    suite_path: Path,
    *,
    model: str,
    backend: str = "native",
    reasoning_effort: str | None = None,
    temperature: float = 0.0,
    timeout: int = 120,
    task_filter: set[str] | None = None,
    out_file: Path,
) -> None:
    if out_file.is_file():
        print(f"[SKIP] {label} already exists: {out_file.name}", flush=True)
        return
    print(f"\n=== START {label} ({model} | {backend} | reasoning={reasoning_effort}) ===", flush=True)
    t0 = time.monotonic()
    report = run_benchmark(
        str(suite_path),
        provider="ollama",
        model=model,
        backend=backend,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        timeout_seconds=timeout,
        task_filter=task_filter,
    )
    out_file.write_text(report.to_json() + "\n", encoding="utf-8")
    dt = time.monotonic() - t0
    print(
        f"=== DONE {label}: mean={report.mean_score:.2f} | valid={report.valid_rate*100:.1f}% | "
        f"pass={report.pass_rate*100:.1f}% | time={dt:.1f}s ===",
        flush=True,
    )


def main() -> None:
    runs = [
        # 1. Clean 3DCodeBench v2 on bonsai-2:27b (MeshCoder v2 already in eval_meshcoder_v2_bonsai27b.json)
        ("3DCodeBench / bonsai-2:27b", SUITE_3DCODEBENCH, "bonsai-2:27b", "native", "none", 120, None, EXT_DIR / "eval_3dcodebench_v2_bonsai27b.json"),
        # 2. bonsai-2:9b (bonsai-2-32k, 3.2 GB ternary)
        ("MeshCoder / bonsai-2:9b", SUITE_MESHCODER, "bonsai-2-32k", "native", "low", 150, None, EXT_DIR / "eval_meshcoder_v2_bonsai9b.json"),
        ("3DCodeBench / bonsai-2:9b", SUITE_3DCODEBENCH, "bonsai-2-32k", "native", "low", 150, None, EXT_DIR / "eval_3dcodebench_v2_bonsai9b.json"),
        # 3. qwen2.5-coder:14b (9.0 GB Q4_K_M)
        ("MeshCoder / qwen2.5-coder:14b", SUITE_MESHCODER, "qwen2.5-coder:14b", "native", None, 120, None, EXT_DIR / "eval_meshcoder_v2_qwen14b.json"),
        ("3DCodeBench / qwen2.5-coder:14b", SUITE_3DCODEBENCH, "qwen2.5-coder:14b", "native", None, 120, None, EXT_DIR / "eval_3dcodebench_v2_qwen14b.json"),
        # 4. qwen2.5-coder:7b (4.7 GB Q4_K_M)
        ("MeshCoder / qwen2.5-coder:7b", SUITE_MESHCODER, "qwen2.5-coder:7b", "native", None, 120, None, EXT_DIR / "eval_meshcoder_v2_qwen7b.json"),
        ("3DCodeBench / qwen2.5-coder:7b", SUITE_3DCODEBENCH, "qwen2.5-coder:7b", "native", None, 120, None, EXT_DIR / "eval_3dcodebench_v2_qwen7b.json"),
        # 5. mimo-v2.6:latest (6.6 GB)
        ("MeshCoder / mimo-v2.6", SUITE_MESHCODER, "mimo-v2.6:latest", "native", None, 120, None, EXT_DIR / "eval_meshcoder_v2_mimo.json"),
        ("3DCodeBench / mimo-v2.6", SUITE_3DCODEBENCH, "mimo-v2.6:latest", "native", None, 120, None, EXT_DIR / "eval_3dcodebench_v2_mimo.json"),
        # 6. Harness ablation: OpenCode CLI on MeshCoder (2 representative objects)
        ("MeshCoder-OpenCode / qwen2.5-coder:14b", SUITE_MESHCODER, "qwen2.5-coder:14b", "opencode", None, 120, {"meshcoder_simpledesk", "meshcoder_coffeetable"}, EXT_DIR / "eval_meshcoder_opencode_qwen14b.json"),
        ("MeshCoder-OpenCode / bonsai-2:27b", SUITE_MESHCODER, "bonsai-2:27b", "opencode", None, 120, {"meshcoder_simpledesk", "meshcoder_coffeetable"}, EXT_DIR / "eval_meshcoder_opencode_bonsai27b.json"),
    ]

    for label, suite_path, model, backend, reff, timeout, tfilter, out_file in runs:
        try:
            run_one(
                label,
                suite_path,
                model=model,
                backend=backend,
                reasoning_effort=reff,
                timeout=timeout,
                task_filter=tfilter,
                out_file=out_file,
            )
        except Exception as exc:
            print(f"[ERROR] {label}: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
