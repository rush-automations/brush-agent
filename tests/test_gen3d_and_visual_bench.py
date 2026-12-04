from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

import brush_agent as ba
from brush_agent.gen3d import bake_glb_to_brush_vertex_colors, unload_ollama_models
from brush_agent.visual_bench import T3BENCH_MINI_TASKS, judge_glb_visual, render_multiview_sheet


def test_bake_glb_and_add_glb_and_multiview_sheet(tmp_path: Path):
    # Create a raw GLB mesh and a reference image
    b = ba.MeshBuilder()
    b.lathe([(0.01, 0.0), (0.2, 0.1), (0.15, 0.4), (0.22, 0.5)], center=(1.0, 2.0, 3.0), color=ba.srgb(128, 128, 128), seg=16)
    raw_glb = tmp_path / "raw.glb"
    b.write_glb(raw_glb)

    ref_img = tmp_path / "ref.png"
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    for y in range(20, 108):
        for x in range(30, 98):
            img.putpixel((x, y), (45, 145, 55) if y < 64 else (120, 75, 42))
    img.save(ref_img)

    baked_glb = tmp_path / "baked.glb"
    stats = bake_glb_to_brush_vertex_colors(raw_glb, baked_glb, target_height_m=2.0, ref_image=ref_img)
    assert stats["vertices"] > 0
    assert abs(stats["size_m"][2] - 2.0) < 0.05
    assert abs(stats["bounds_z_up"]["min"][2]) < 0.02

    # Merge into a scene with MeshBuilder.add_glb
    scene = ba.MeshBuilder()
    scene.box(-2, -2, -0.05, 2, 2, 0.0, ba.srgb(190, 185, 175))
    added = scene.add_glb(baked_glb, offset=(0.5, -0.3, 0.0), rotate_z_deg=35.0, ground_z=0.0)
    assert added > 0
    scene_glb = tmp_path / "scene.glb"
    scene.write_glb(scene_glb)
    assert ba.is_valid_glb(scene_glb)

    # Render GPTEval3D 6-view RGB + Normal sheet
    sheet_png = tmp_path / "sheet.png"
    render_multiview_sheet(scene_glb, sheet_png, tile_size=160)
    assert sheet_png.is_file()
    sheet = Image.open(sheet_png)
    assert sheet.size == (480, 320)


def test_unload_ollama_and_visual_judge_primitive_cap(tmp_path: Path):
    unloaded_models: list[str] = []

    class MockOllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            if self.path == "/api/ps":
                models = [] if unloaded_models else [{"name": "bonsai-2:27b", "size_vram": 8_900_000_000}]
                body = json.dumps({"models": models}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/generate" and payload.get("keep_alive") == 0:
                unloaded_models.append(str(payload.get("model")))
                body = b'{"done": true}'
            elif self.path == "/v1/chat/completions":
                # Simulate judge returning primitive_stack_detected=True with high raw shape_realism
                judge_json = json.dumps(
                    {
                        "shape_realism": 6.5,
                        "prompt_alignment": 5.0,
                        "geometry_quality": 4.0,
                        "color_and_detail": 4.0,
                        "primitive_stack_detected": True,
                        "critique": "Looks like a cylinder topped by a sphere.",
                    }
                )
                body = json.dumps({"choices": [{"message": {"content": judge_json}}]}).encode("utf-8")
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockOllamaHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        evicted = unload_ollama_models(f"http://127.0.0.1:{port}")
        assert evicted == ["bonsai-2:27b"]

        b = ba.MeshBuilder()
        b.cyl((0, 0, 0), (0, 0, 1.5), 0.15, ba.srgb(110, 75, 45))
        b.sphere((0, 0, 2.0), 0.7, ba.srgb(60, 140, 60))
        tree_glb = tmp_path / "blocky_tree.glb"
        b.write_glb(tree_glb)

        score = judge_glb_visual(
            tree_glb,
            T3BENCH_MINI_TASKS[0].prompt,
            task_id="t3_oak_tree",
            judge_provider="ollama",
            judge_model="bonsai-2:27b",
            ollama_base_url=f"http://127.0.0.1:{port}",
        )
        assert score.valid is True
        assert score.primitive_stack_detected is True
        # Anti-primitive cap enforces shape_realism <= 3.0 even if judge output 6.5
        assert score.shape_realism <= 3.0
        assert score.overall_score < 50.0
    finally:
        server.shutdown()
        server.server_close()


def test_geometry_modifiers_and_sdf_sculpt(tmp_path: Path):
    import numpy as np

    # 1. Proportional soft-deform, bend, taper, twist, subdivide_smooth, recolor_region, mirror
    b = ba.MeshBuilder()
    b.rounded_box(-0.3, -0.3, 0.0, 0.3, 0.3, 1.2, r=0.04, color=ba.srgb(140, 120, 100))
    b.subdivide_smooth(iterations=1, taubin_steps=2)
    b.deform_region((0.0, 0.0, 1.1), radius=0.45, translate=(0.0, 0.0, 0.2), scale_xyz=(1.4, 1.4, 1.0))
    b.bend(18.0, axis="z", bend_dir="x", z_range=(0.2, 1.2))
    b.taper(1.0, 0.85, axis="z")
    b.twist(20.0, axis="z")
    recolored = b.recolor_region(ba.srgb(210, 110, 45), z_range=(0.8, 2.0), strength=0.9)
    assert recolored > 0

    mod_glb = tmp_path / "modified.glb"
    b.write_glb(mod_glb)
    assert ba.is_valid_glb(mod_glb)
    st = ba.inspect_glb(mod_glb)
    assert st["vertices"] > 100
    assert st["bounds_z_up"]["max"][2] > 1.3

    # 2. Pure-NumPy SDF smooth-blended organic sculpting
    b2 = ba.MeshBuilder()

    def organic_chair_sdf(pts: np.ndarray) -> np.ndarray:
        seat = ba.sdf_box(pts, (0.0, 0.0, 0.45), (0.28, 0.26, 0.05), r=0.03)
        back = ba.sdf_capsule(pts, (0.0, 0.22, 0.48), (0.0, 0.26, 0.92), 0.14)
        return ba.sdf_smooth_union(seat, back, k=0.08)

    n_tris = b2.sdf_sculpt(organic_chair_sdf, (-0.4, -0.4, 0.25), (0.4, 0.45, 1.15), color=ba.srgb(95, 125, 88), resolution=26)
    assert n_tris > 100
    b2.mirror("x", merge=False)
    sdf_glb = tmp_path / "sdf.glb"
    b2.write_glb(sdf_glb)
    assert ba.is_valid_glb(sdf_glb)


def test_closed_loop_visual_verifier_and_automatic_rollback(tmp_path: Path):
    """Verify that when Turn 2 scores worse than Turn 1, the harness rolls back to Turn 1's GLB."""
    call_idx = {"n": 0}
    seen_events: list[dict] = []

    class RollbackMockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            sys_msg = str((payload.get("messages") or [{}])[0].get("content") or "")
            is_judge = "GPTEval3D" in sys_msg

            if is_judge:
                # Turn 1 gets 82/100; Turn 2 regresses to 25/100 -> must trigger rollback!
                call_idx["judge"] = call_idx.get("judge", 0) + 1
                if call_idx["judge"] == 1:
                    content = json.dumps(
                        {
                            "shape_realism": 8.5,
                            "prompt_alignment": 8.0,
                            "geometry_quality": 8.0,
                            "color_and_detail": 8.0,
                            "primitive_stack_detected": False,
                            "critique": "Clean tall rounded vase.",
                        }
                    )
                else:
                    content = json.dumps(
                        {
                            "shape_realism": 2.0,
                            "prompt_alignment": 3.0,
                            "geometry_quality": 2.0,
                            "color_and_detail": 3.0,
                            "primitive_stack_detected": True,
                            "critique": "Regressed into a tiny flat box.",
                        }
                    )
            else:
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    # Turn 1: tall 1.2m rounded sculpture
                    content = (
                        "```python\n"
                        "import brush_agent as ba\n"
                        "b = ba.MeshBuilder()\n"
                        "b.lathe([(0.01,0),(0.25,0.2),(0.18,0.8),(0.22,1.2)], color=ba.srgb(190,110,75))\n"
                        "b.write_glb('output.glb')\n"
                        "```"
                    )
                elif call_idx["n"] == 2:
                    # Turn 2: terrible regression (0.1m tiny box)
                    content = (
                        "```python\n"
                        "import brush_agent as ba\n"
                        "b = ba.MeshBuilder()\n"
                        "b.box(0,0,0,0.1,0.1,0.1, ba.srgb(50,50,50))\n"
                        "b.write_glb('output.glb')\n"
                        "```"
                    )
                else:
                    content = "DONE Keeping Turn 1's best checkpoint."

            body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), RollbackMockHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        in_glb = tmp_path / "in.glb"
        out_glb = tmp_path / "out.glb"
        b = ba.MeshBuilder()
        b.box(-0.5, -0.5, 0, 0.5, 0.5, 1.0, ba.srgb(180, 180, 180))
        b.write_glb(in_glb)

        cfg = ba.HarnessConfig(
            provider="ollama",
            model="mock-vlm",
            ollama_base_url=f"http://127.0.0.1:{port}/v1",
            backend="native",
            vision=True,
            max_turns=3,
            enabled_tools=["mesh_builder", "modifiers", "vision"],
        )
        res = ba.run_glb_agent(in_glb, out_glb, "Build a tall terracotta vase", config=cfg, on_event=seen_events.append)
        assert res.success is True
        assert any(e.get("type") == "preview" for e in seen_events)
        assert any(e.get("type") == "rollback" and e.get("restored_turn") == 1 for e in seen_events)
        # Final output must be Turn 1's 1.2m vase, NOT Turn 2's 0.1m box!
        final_stats = ba.inspect_glb(out_glb)
        assert final_stats["size_m"][2] > 1.0
    finally:
        server.shutdown()
        server.server_close()
