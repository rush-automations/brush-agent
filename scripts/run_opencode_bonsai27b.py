"""Run OpenCode CLI with bonsai-2:27b on both industry-standard suites (MeshCoder & 3DCodeBench).

Must be run outside the sandbox proxy so OpenCode's HTTP client can reach localhost:11434 directly.
"""

from __future__ import annotations

import time
from pathlib import Path

from brush_agent.bench import run_benchmark


EXT = Path(__file__).resolve().parent.parent / ".brush-bench-cache" / "external"


def run_suite(label: str, suite_file: Path, out_file: Path, timeout: int = 180) -> None:
    print(f"\n=== START {label} (opencode / ollama / bonsai-2:27b, timeout={timeout}s) ===", flush=True)
    t0 = time.monotonic()
    report = run_benchmark(
        str(suite_file),
        provider="ollama",
        model="bonsai-2:27b",
        backend="opencode",
        timeout_seconds=timeout,
    )
    out_file.write_text(report.to_json() + "\n", encoding="utf-8")
    dt = time.monotonic() - t0
    print(
        f"=== DONE {label}: mean={report.mean_score:.2f} | valid={report.valid_rate*100:.1f}% | "
        f"pass={report.pass_rate*100:.1f}% | time={dt:.1f}s ===",
        flush=True,
    )
    for t in report.tasks:
        print(
            f"  {t.task_id:28s} valid={str(t.valid):5s} score={t.score:5.1f} "
            f"t={t.elapsed_s:5.1f}s err={str(t.error)[:90]}",
            flush=True,
        )


def main() -> None:
    run_suite(
        "MeshCoder / OpenCode / bonsai-2:27b",
        EXT / "suite_meshcoder.json",
        EXT / "eval_meshcoder_opencode_bonsai27b_host.json",
        timeout=180,
    )
    run_suite(
        "3DCodeBench / OpenCode / bonsai-2:27b",
        EXT / "suite_3dcodebench.json",
        EXT / "eval_3dcodebench_opencode_bonsai27b_host.json",
        timeout=180,
    )


if __name__ == "__main__":
    main()
