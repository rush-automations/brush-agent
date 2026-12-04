from __future__ import annotations

import base64
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import brush_agent as ba
from brush_agent.studio_server import DEFAULT_DIST_DIR, StudioState, make_handler


def test_write_ply_and_glb_to_ply(tmp_path: Path):
    b = ba.MeshBuilder()
    b.box(0, 0, 0, 1, 2, 3, ba.srgb(200, 150, 100))
    glb_path = tmp_path / "box.glb"
    b.write_glb(glb_path)

    ply = ba.glb_to_ply_bytes(glb_path)
    assert ply.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"element vertex 8\n" in ply
    assert b"element face 12\n" in ply


def test_studio_server_endpoints(tmp_path: Path):
    dist = DEFAULT_DIST_DIR if (DEFAULT_DIST_DIR / "index.html").is_file() else tmp_path
    if dist == tmp_path:
        (tmp_path / "index.html").write_text("<html><body>Brush Studio</body></html>", encoding="utf-8")

    state = StudioState(dist_dir=dist)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. Index HTML
        html = opener.open(f"{base}/", timeout=5).read().decode("utf-8")
        assert "Brush Studio" in html

        # 2. Health & presets
        health = json.loads(opener.open(f"{base}/api/health", timeout=5).read().decode("utf-8"))
        assert health["ok"] is True
        tool_ids = {t["id"] for t in health["available_tools"]}
        assert {"mesh_builder", "edit_ops", "scene_inspect", "fastpass", "vision"} <= tool_ids

        presets = json.loads(opener.open(f"{base}/api/presets", timeout=5).read().decode("utf-8"))
        assert len(presets["presets"]) >= 4

        ply = opener.open(f"{base}/api/presets/empty_room.ply", timeout=5).read()
        assert ply.startswith(b"ply\nformat binary_little_endian 1.0\n")

        # 3. Fast Pass endpoint on a sampled room scan
        import numpy as np
        from brush_agent.bench import sample_surface

        b = ba.MeshBuilder()
        b.box(0, 0, -0.05, 4, 4, 0, ba.srgb(200, 195, 185))
        b.box(0, 4, 0, 4, 4.1, 2.8, ba.srgb(220, 220, 220))
        b.box(-0.1, 0, 0, 0, 4, 2.8, ba.srgb(220, 220, 220))
        raw_p = tmp_path / "raw.glb"
        b.write_glb(raw_p)
        pts, cols = sample_surface(ba.read_glb(raw_p, to_z_up=True), n_samples=3000, seed=0)
        glb_p = tmp_path / "room.glb"
        ba.write_glb(glb_p, pts, np.arange(len(pts), dtype=np.int32).reshape(-1, 3), cols, from_z_up=True)
        req = urllib.request.Request(
            f"{base}/api/fastpass",
            data=json.dumps({"glb_base64": base64.b64encode(glb_p.read_bytes()).decode("ascii")}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        fp = json.loads(opener.open(req, timeout=15).read().decode("utf-8"))
        assert fp["stats"]["vertices"] > 0
        assert base64.b64decode(fp["ply_b64"]).startswith(b"ply\n")
    finally:
        server.shutdown()
        server.server_close()


def test_modular_tool_prompts():
    from brush_agent.native_harness import build_native_system_prompt

    base_prompt = build_native_system_prompt(set())
    assert "uv" in base_prompt and "# /// script" in base_prompt
    assert "brush_agent" not in base_prompt

    builder_only = build_native_system_prompt({"mesh_builder"})
    assert "MeshBuilder()" in builder_only
    assert "rounded_box" in builder_only
    assert "delete_box" not in builder_only
    assert "fastpass" not in builder_only

    full = build_native_system_prompt({"mesh_builder", "edit_ops", "scene_inspect", "fastpass"})
    assert "delete_box" in full
    assert "slice_clusters" in full
    assert "fastpass.run_glb" in full
