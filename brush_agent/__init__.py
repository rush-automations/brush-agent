"""brush_agent — GLB -> GLB 3D coding agent toolkit backed by OpenCode CLI (OpenRouter or Ollama).

Quick start (CLI)::

    brush-agent run input.glb output.glb "clean up the room walls and floor" \\
        --provider openrouter --model anthropic/claude-sonnet-4

    brush-agent run input.glb output.glb "straighten the walls and add a table" \\
        --provider ollama --model qwen2.5-coder:14b

Quick start (Python)::

    import brush_agent as ba

    info = ba.inspect_glb("input.glb")
    b = ba.MeshBuilder()
    b.box(-2, -2, 0, 2, 2, 0.05, ba.srgb(210, 200, 185))
    b.write_glb("output.glb")
"""

from __future__ import annotations

import importlib

from . import bench, fastpass, gen3d, modifiers, visual_bench
from .bench import BenchReport, BenchTask, TaskScore, run_benchmark, score_glb
from .builder import MAT, MeshBuilder, scale, srgb
from .frame import RoomFrame
from .modifiers import (
    sdf_box,
    sdf_capsule,
    sdf_smooth_intersect,
    sdf_smooth_subtract,
    sdf_smooth_union,
    sdf_sphere,
    sdf_torus,
)
from .gen3d import (
    Gen3DConfig,
    bake_glb_to_brush_vertex_colors,
    gen3d_status,
    generate_3d_asset,
    unload_ollama_models,
)
from .glb import (
    GLBMesh,
    glb_to_ply_bytes,
    inspect_components,
    inspect_glb,
    inspect_point_cloud,
    is_valid_glb,
    linear_to_srgb_u8,
    load_glb_points,
    read_glb,
    render_preview,
    slice_clusters,
    srgb_u8_to_linear,
    write_glb,
    write_glb_bytes,
    write_ply_bytes,
    y_up_to_z_up,
    z_up_to_y_up,
)
from .harness import HarnessConfig, RunResult, build_opencode_config, run_glb_agent
from .photogrammetry import analyze_photo, analyze_photos
from .photos import load_image, pixel_ray, plane_mosaic, project, ray_at_height, wall_plane_points
from .scan import band_percentiles, dense_mask, mesh_points, min_area_rect_angle, ransac_lines, raster, save_png

__version__ = "0.2.0"

try:  # Optional Blender-only pieces (legacy MCP workflow)
    import bpy  # noqa: F401

    from .brush import addon_ui, backup_brushmesh, client, download_captures, publish, restore_brushmesh, scan_state
    from .builder import ensure_materials
    from .photos import camera_dict, capture_cameras
    from .verify import look_through, restore_camera, scene_objects_report, viewport_shading
except ImportError:
    pass


def reload():
    """Re-import every submodule."""
    import sys

    for name in sorted([m for m in sys.modules if m.startswith(__name__ + ".")], reverse=True):
        importlib.reload(sys.modules[name])
    return importlib.reload(sys.modules[__name__])
