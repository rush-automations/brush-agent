from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import brush_agent as ba
from brush_agent.cli import main as cli_main
from brush_agent.fastpass import run_glb as fastpass_run_glb
from brush_agent.glb import (
    inspect_glb,
    is_valid_glb,
    linear_to_srgb_u8,
    read_glb,
    render_preview,
    srgb_u8_to_linear,
    write_glb,
    y_up_to_z_up,
    z_up_to_y_up,
)
from brush_agent.harness import HarnessConfig, build_opencode_config, run_glb_agent


def test_axis_and_color_roundtrip():
    pts = np.array([[1.2, -3.4, 2.5], [0.0, 0.0, 0.0], [-5.0, 2.0, -1.0]])
    assert np.allclose(z_up_to_y_up(y_up_to_z_up(pts)), pts)
    assert np.allclose(y_up_to_z_up(z_up_to_y_up(pts)), pts)

    u8 = np.array([[0, 128, 255], [40, 180, 90]], dtype=np.uint8)
    lin = srgb_u8_to_linear(u8)
    assert np.array_equal(linear_to_srgb_u8(lin), u8)


def test_mesh_builder_primitives_and_glb_roundtrip(tmp_path: Path):
    frame = ba.RoomFrame((1.5, -2.0), 30.0, -0.5)
    b = ba.MeshBuilder()
    b.tiled_floor(-1.0, 1.0, -1.0, 0.0, tile=(0.5, 0.5))
    b.box(-1.0, 0.0, 0.0, 1.0, 0.2, 2.5, ba.srgb(200, 190, 180))
    b.obox((0.0, -0.5, 0.5), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.2, 0.2, 0.2, ba.srgb(120, 80, 40))
    b.bar((-0.5, -0.5, 0.0), (0.5, -0.5, 1.0), 0.05, 0.05, ba.srgb(50, 50, 50))
    b.cyl((0.0, -0.5, 0.0), (0.0, -0.5, 1.0), 0.1, ba.srgb(90, 90, 100), seg=12)
    b.ring((0.0, -0.5, 1.5), (0, 1, 0), 0.1, 0.15, 0.04, ba.srgb(240, 220, 180), seg=16)
    b.disc((0.0, -0.5, 2.4), (0, 0, -1), 0.15, ba.srgb(255, 255, 240), seg=16)
    b.quad([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], ba.srgb(60, 120, 180))
    b.grid_quad((-0.5, 0.0, 0.5), (1.0, 0, 0), (0, 0, 1.0), 3, 2, lambda s, t: (s, t, 0.5))
    b.slats(-0.8, 0.8, 0.0, 0.0, 2.0, pitch=0.2, seg=6)

    out_glb = tmp_path / "room.glb"
    stats = b.write_glb(out_glb, frame=frame)
    assert is_valid_glb(out_glb)
    assert stats["vertices"] > 100 and stats["faces"] > 100

    loaded = read_glb(out_glb, to_z_up=True)
    assert len(loaded.vertices) == stats["vertices"]
    assert len(loaded.faces) == stats["faces"]

    # In-place edit via from_glb + delete_where
    b2 = ba.MeshBuilder.from_glb(out_glb, frame=frame)
    removed = b2.delete_where(lambda x, y, z: z > 2.0)
    assert removed > 0
    edited_glb = tmp_path / "edited.glb"
    stats2 = b2.write_glb(edited_glb, frame=frame)
    assert stats2["vertices"] < stats["vertices"]
    assert is_valid_glb(edited_glb)

    # Preview PNG rendering
    preview_png = tmp_path / "preview.png"
    render_preview(out_glb, preview_png, size=128)
    assert preview_png.is_file() and preview_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_mesh_builder_add_build123d_duck_typed(tmp_path: Path):
    # Duck-type a build123d Part/Shape with .tessellate(tolerance, angular_tolerance)
    class FakeVec:
        def __init__(self, x: float, y: float, z: float):
            self.X, self.Y, self.Z = x, y, z

    class FakePart:
        def tessellate(self, tolerance: float, angular_tolerance: float):
            assert tolerance > 0 and angular_tolerance > 0
            verts = [FakeVec(0, 0, 0), FakeVec(1000, 0, 0), FakeVec(0, 1000, 0)]
            tris = [(0, 1, 2)]
            return verts, tris

    b = ba.MeshBuilder()
    added = b.add_build123d(SimpleNamespace(part=FakePart()), ba.srgb(200, 100, 50), scale_factor=0.001, offset=(1.0, 2.0, 3.0))
    assert added == 1
    verts, faces, _ = b.to_arrays()
    assert faces.shape == (1, 3)
    assert np.allclose(verts, [[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [1.0, 3.0, 3.0]])


def test_fastpass_run_glb_end_to_end(tmp_path: Path):
    from tests.test_fastpass import _synthetic_room

    xyz, rgb, _ = _synthetic_room()
    # Turn the point cloud into degenerate triangles so it serializes as a valid GLB
    n = (len(xyz) // 3) * 3
    faces = np.arange(n, dtype=np.int32).reshape(-1, 3)
    in_glb = tmp_path / "scan.glb"
    out_glb = tmp_path / "clean.glb"
    report = tmp_path / "scene.json"
    write_glb(in_glb, xyz[:n], faces, rgb[:n], from_z_up=True, colors_linear=True)

    scene = fastpass_run_glb(in_glb, out_glb, report_path=report)
    assert is_valid_glb(out_glb)
    assert report.is_file()
    info = inspect_glb(out_glb)
    assert info["vertices"] > 0 and info["faces"] > 0
    assert abs(scene.height - 3.0) < 0.2


def test_opencode_config_openrouter_and_ollama():
    cfg_or = HarnessConfig(provider="openrouter", model="anthropic/claude-sonnet-4", openrouter_api_key="sk-test")
    doc_or = build_opencode_config(cfg_or)
    assert doc_or["model"] == "openrouter/anthropic/claude-sonnet-4"
    assert doc_or["provider"]["openrouter"]["options"]["baseURL"] == "https://openrouter.ai/api/v1"
    assert "anthropic/claude-sonnet-4" in doc_or["provider"]["openrouter"]["models"]

    cfg_ol = HarnessConfig(provider="ollama", model="qwen2.5-coder:14b", ollama_base_url="http://127.0.0.1:11434")
    doc_ol = build_opencode_config(cfg_ol)
    assert doc_ol["model"] == "ollama/qwen2.5-coder:14b"
    assert doc_ol["provider"]["ollama"]["options"]["baseURL"] == "http://127.0.0.1:11434/v1"
    assert "qwen2.5-coder:14b" in doc_ol["provider"]["ollama"]["models"]


def test_run_glb_agent_with_mock_opencode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    in_glb = tmp_path / "in.glb"
    out_glb = tmp_path / "out.glb"
    b = ba.MeshBuilder()
    b.box(0, 0, 0, 1, 1, 1, ba.srgb(150, 150, 150))
    b.write_glb(in_glb)

    # Create a tiny cross-platform fake opencode executable using Python
    fake_script = tmp_path / "fake_opencode.py"
    fake_script.write_text(
        "import json, pathlib, sys\n"
        "import brush_agent as ba\n"
        "assert pathlib.Path('input.glb').is_file()\n"
        "assert pathlib.Path('opencode.json').is_file()\n"
        "assert pathlib.Path('AGENTS.md').is_file()\n"
        "b = ba.MeshBuilder()\n"
        "b.box(0, 0, 0, 2, 2, 2, ba.srgb(80, 180, 120))\n"
        "b.write_glb('output.glb')\n"
        "print(json.dumps({'type': 'text', 'part': {'text': 'Built 2m cube in output.glb'}}), flush=True)\n",
        encoding="utf-8",
    )

    if sys.platform == "win32":
        wrapper = tmp_path / "opencode.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{fake_script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "opencode"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)

    monkeypatch.setattr("shutil.which", lambda name: str(wrapper))

    seen_events: list[dict] = []
    res = run_glb_agent(
        in_glb,
        out_glb,
        "make the cube 2m wide",
        config=HarnessConfig(provider="ollama", model="qwen2.5-coder:14b"),
        on_event=seen_events.append,
    )
    assert res.success is True
    assert res.output_glb == out_glb.resolve()
    assert is_valid_glb(out_glb)
    assert res.stats is not None and res.stats["size_m"] == [2.0, 2.0, 2.0]
    assert "Built 2m cube" in res.reply
    assert len(seen_events) == 1


def test_cli_inspect_and_fastpass(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    in_glb = tmp_path / "box.glb"
    b = ba.MeshBuilder()
    b.box(-1, -1, 0, 1, 1, 2, ba.srgb(180, 160, 140))
    b.write_glb(in_glb)

    preview = tmp_path / "p.png"
    rc = cli_main(["inspect", str(in_glb), "--preview", str(preview)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["vertices"] == 8 and out["faces"] == 12
    assert preview.is_file()


def test_curved_organic_primitives_glb_roundtrip(tmp_path: Path):
    b = ba.MeshBuilder()
    b.sphere((0, 0, 0.5), 0.25, ba.srgb(220, 120, 90), scale_xyz=(1.2, 1.0, 0.8))
    b.capsule((-0.5, 0, 0.2), (-0.5, 0, 0.8), 0.06, ba.srgb(90, 95, 100))
    b.rounded_box(0.5, -0.3, 0.0, 1.3, 0.3, 0.45, r=0.05, color=ba.srgb(185, 140, 95))
    b.lathe([(0.12, 0.0), (0.18, 0.15), (0.09, 0.32), (0.13, 0.42)], center=(-1.2, 0, 0), color=ba.srgb(210, 200, 185))
    b.tube([(0, 0.8, 0), (0, 0.8, 0.5), (0.3, 0.8, 0.7), (0.6, 0.8, 0.5)], 0.03, ba.srgb(50, 50, 55))
    b.loft(
        [
            [(-0.2, -0.9, 0.0), (0.2, -0.9, 0.0), (0.2, -0.7, 0.0), (-0.2, -0.7, 0.0)],
            [(-0.15, -0.85, 0.4), (0.15, -0.85, 0.4), (0.15, -0.75, 0.4), (-0.15, -0.75, 0.4)],
        ],
        ba.srgb(120, 160, 140),
    )
    b.torus((1.2, 0.8, 0.3), (0, 0, 1), 0.2, 0.04, ba.srgb(240, 200, 90))

    out_glb = tmp_path / "curved.glb"
    stats = b.write_glb(out_glb)
    assert is_valid_glb(out_glb)
    assert stats["vertices"] > 1000 and stats["faces"] > 1500
    loaded = read_glb(out_glb, to_z_up=True)
    assert np.isfinite(loaded.vertices).all()
