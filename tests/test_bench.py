from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import brush_agent as ba
from brush_agent.bench import (
    bbox_iou,
    generate_builtin_suite,
    generate_hard_suite,
    generate_real_suite,
    load_suite,
    run_benchmark,
    score_glb,
)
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


def test_hard_suite_and_components_and_delete_box(tmp_path: Path):
    hard = generate_hard_suite(tmp_path / "hard")
    assert len(hard) == 6
    for t in hard:
        assert ba.is_valid_glb(t.input_glb)
        assert ba.is_valid_glb(t.target_glb)

    # Verify inspect_components + delete_box on the 3-pedestal scene
    ped_task = next(t for t in hard if t.id == "blenderbench_move_recolor_delete")
    comps = ba.inspect_components(ped_task.input_glb)
    assert len(comps) == 3

    b = ba.MeshBuilder.from_glb(ped_task.input_glb)
    removed = b.delete_box(1.2, -0.4, 0.0, 2.0, 0.4, 1.0)
    assert removed == 8
    out = tmp_path / "two_peds.glb"
    b.write_glb(out)
    assert len(ba.inspect_components(out)) == 2


def test_native_harness_with_mock_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    in_glb = tmp_path / "in.glb"
    out_glb = tmp_path / "out.glb"
    b = ba.MeshBuilder()
    b.box(0, 0, 0, 1, 1, 1, ba.srgb(150, 150, 150))
    b.write_glb(in_glb)

    calls = {"n": 0}

    def fake_chat(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            code = (
                "```python\n"
                "import brush_agent as ba\n"
                "b = ba.MeshBuilder()\n"
                "b.box(0, 0, 0, 2, 1, 0.5, ba.srgb(190, 145, 95))\n"
                "b.write_glb('output.glb')\n"
                "```"
            )
            return {"choices": [{"message": {"content": code}}]}
        return {"choices": [{"message": {"content": "DONE: Built the 2x1x0.5m plinth."}}]}

    monkeypatch.setattr("brush_agent.native_harness._chat_completion", fake_chat)

    res = ba.run_glb_agent(
        in_glb,
        out_glb,
        "build a 2x1x0.5m plinth",
        config=ba.HarnessConfig(provider="ollama", model="bonsai-2:27b", backend="native", reasoning_effort="none"),
    )
    assert res.success is True
    assert res.output_glb == out_glb.resolve()
    assert res.stats is not None and res.stats["size_m"] == [2.0, 1.0, 0.5]
    assert calls["n"] == 2


def test_real_suite_transform_duplicate_and_build_room_builder(tmp_path: Path):
    real = generate_real_suite(tmp_path / "real")
    assert len(real) == 8
    for t in real:
        assert ba.is_valid_glb(t.input_glb)
        assert ba.is_valid_glb(t.target_glb)

    # Test transform_box (90 deg rotation around sofa center + recolor)
    sofa_task = next(t for t in real if t.id == "real_rotate_and_recolor_sofa")
    b = ba.MeshBuilder.from_glb(sofa_task.input_glb)
    moved = b.transform_box(-0.5, -0.95, 0.0, 1.5, -0.05, 0.8, rotate_z_deg=90.0, color=ba.srgb(45, 70, 120))
    assert moved == 8
    out_sofa = tmp_path / "sofa_rot.glb"
    b.write_glb(out_sofa)
    assert score_glb(out_sofa, sofa_task.target_glb, tau=sofa_task.tau).score > 95.0

    # Test duplicate_box (colonnade)
    col_task = next(t for t in real if t.id == "real_duplicate_colonnade")
    b2 = ba.MeshBuilder.from_glb(col_task.input_glb)
    added1 = b2.duplicate_box(-2.3, -0.3, 0.0, -1.7, 0.3, 3.0, translate=(2.0, 0.0, 0.0))
    added2 = b2.duplicate_box(-2.3, -0.3, 0.0, -1.7, 0.3, 3.0, translate=(4.0, 0.0, 0.0))
    assert added1 > 0 and added2 > 0
    out_col = tmp_path / "col.glb"
    b2.write_glb(out_col)
    assert score_glb(out_col, col_task.target_glb, tau=col_task.tau).score > 95.0

    # Test fastpass.build_room_builder (clean rotated scan + add centered table)
    aug_task = next(t for t in real if t.id == "real_clean_scan_and_add_table")
    scene, b3 = ba.fastpass.build_room_builder(aug_task.input_glb)
    x0, x1, y0, y1 = scene.extent
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    b3.box(cx - 0.7, cy - 0.4, 0.40, cx + 0.7, cy + 0.4, 0.45, ba.srgb(110, 72, 42))
    b3.box(cx - 0.5, cy - 0.25, 0.0, cx + 0.5, cy + 0.25, 0.40, ba.srgb(55, 45, 38))
    out_aug = tmp_path / "aug.glb"
    b3.write_glb(out_aug, frame=scene.room_frame)
    assert score_glb(out_aug, aug_task.target_glb, tau=aug_task.tau).score > 85.0


def test_point_cloud_slice_clusters_and_safe_obox(tmp_path: Path):
    # Build a 4-legged table point cloud and verify inspect_point_cloud detects 4 leg clusters + 1 top
    b = ba.MeshBuilder()
    for lx in (-0.6, 0.6):
        for ly in (-0.35, 0.35):
            b.box(lx - 0.04, ly - 0.04, 0.0, lx + 0.04, ly + 0.04, 0.40, ba.srgb(90, 70, 50))
    b.box(-0.7, -0.45, 0.40, 0.7, 0.45, 0.46, ba.srgb(160, 120, 80))
    # Also verify degenerate obox axes auto-orthogonalize instead of crashing
    b.obox((0, 0, 0.43), (0, 0, 1), (0, 0, 0), (0, 0, 0), 0.1, 0.1, 0.02, ba.srgb(200, 200, 200))
    table_glb = tmp_path / "table.glb"
    b.write_glb(table_glb)

    from brush_agent.bench import sample_surface

    pts, cols = sample_surface(ba.read_glb(table_glb, to_z_up=True), n_samples=4500, seed=0)
    pc_glb = tmp_path / "table_pc.glb"
    ba.write_glb(pc_glb, pts, np.arange(len(pts), dtype=np.int32).reshape(-1, 3), cols, from_z_up=True)

    prof = ba.inspect_point_cloud(pc_glb, n_slices=6)
    assert prof["is_room_scale"] is False
    assert len(prof["height_slices"]) >= 4
    legs = ba.slice_clusters(pts, 0.05, 0.30)
    assert len(legs) == 4
