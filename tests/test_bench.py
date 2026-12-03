from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import brush_agent as ba
from brush_agent.bench import bbox_iou, generate_builtin_suite, load_suite, run_benchmark, score_glb
from brush_agent.cli import main as cli_main


def test_score_glb_identical_and_shifted(tmp_path: Path):
    gt = tmp_path / "gt.glb"
    same = tmp_path / "same.glb"
    shifted = tmp_path / "shifted.glb"

    b = ba.MeshBuilder()
    b.box(0, 0, 0, 2, 1, 1, ba.srgb(190, 145, 95))
    b.write_glb(gt)
    b.write_glb(same)

    b2 = ba.MeshBuilder()
    b2.box(5, 5, 0, 7, 6, 1, ba.srgb(30, 30, 200))
    b2.write_glb(shifted)

    s_same = score_glb(same, gt, tau=0.05)
    assert s_same.valid is True
    assert s_same.score > 96.0
    assert s_same.surface_f1 > 0.95
    assert s_same.bbox_iou == pytest.approx(1.0, abs=1e-4)
    assert s_same.color_score > 0.99

    s_shifted = score_glb(shifted, gt, tau=0.05)
    assert s_shifted.valid is True
    assert s_shifted.surface_f1 == 0.0
    assert s_shifted.bbox_iou == 0.0
    assert s_shifted.score < 20.0


def test_score_glb_invalid_file(tmp_path: Path):
    gt = tmp_path / "gt.glb"
    ba.MeshBuilder().box(0, 0, 0, 1, 1, 1, ba.srgb(120, 120, 120))
    b = ba.MeshBuilder()
    b.box(0, 0, 0, 1, 1, 1, ba.srgb(120, 120, 120))
    b.write_glb(gt)

    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"not a glb")
    s = score_glb(bad, gt)
    assert s.valid is False and s.score == 0.0


def test_bbox_iou():
    a = np.array([[0, 0, 0], [2, 2, 2]], dtype=float)
    b = np.array([[1, 0, 0], [3, 2, 2]], dtype=float)
    # intersection = 1*2*2 = 4, union = 8 + 8 - 4 = 12 -> 1/3
    assert bbox_iou(a, b) == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_builtin_suite_and_fastpass_benchmark(tmp_path: Path):
    tasks = generate_builtin_suite(tmp_path / "suite")
    assert len(tasks) == 6
    for t in tasks:
        assert ba.is_valid_glb(t.input_glb)
        assert ba.is_valid_glb(t.target_glb)

    report = run_benchmark(
        "brush-core",
        provider="fastpass",
        task_filter={"clean_rotated_room_scan"},
        work_root=tmp_path / "work",
    )
    assert report.suite == "brush-core"
    assert report.valid_rate == 1.0
    assert len(report.tasks) == 1
    assert report.tasks[0].score > 65.0
    assert "clean_rotated_room_scan" in report.to_markdown()


def test_custom_suite_manifest_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    gt = tmp_path / "target.glb"
    inp = tmp_path / "in.glb"
    b = ba.MeshBuilder()
    b.box(0, 0, 0, 4, 4, 2.8, ba.srgb(200, 200, 200))
    b.write_glb(inp)
    b.write_glb(gt)

    manifest = tmp_path / "suite.json"
    manifest.write_text(
        json.dumps(
            {
                "name": "mini-custom",
                "tasks": [
                    {
                        "id": "identity_room",
                        "prompt": "keep the room clean",
                        "input_glb": "in.glb",
                        "target_glb": "target.glb",
                        "tau": 0.15,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    name, tasks = load_suite(manifest, tmp_path / "cache")
    assert name == "mini-custom" and len(tasks) == 1

    out_json = tmp_path / "report.json"
    rc = cli_main(
        [
            "bench",
            "--suite",
            str(manifest),
            "--provider",
            "fastpass",
            "--work-root",
            str(tmp_path / "w"),
            "--out",
            str(out_json),
            "--json",
        ]
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["suite"] == "mini-custom"
    assert out_json.is_file()
