"""brush_agent — helpers for agents that clean up and augment Brush scans in Blender.

Load inside Blender (MCP ``execute_blender_code``)::

    import sys; sys.path.insert(0, r"<path to this repo>")
    import brush_agent as ba; ba.reload()

Modules: ``frame`` (room coordinates), ``scan`` (point analysis), ``photos`` (capture
projection), ``builder`` (geometry -> BrushMesh), ``brush`` (add-on: captures, backup,
publish), ``verify`` (compare with photos). See the skills in ``.claude/skills/``.
"""

from __future__ import annotations

import importlib

from .frame import RoomFrame
from .scan import band_percentiles, dense_mask, min_area_rect_angle, ransac_lines, raster

__version__ = "0.1.0"

try:  # Blender-only pieces
    import bpy  # noqa: F401

    from .brush import addon_ui, backup_brushmesh, client, download_captures, publish, restore_brushmesh, scan_state
    from .builder import MAT, MeshBuilder, ensure_materials, scale, srgb
    from .photos import camera_dict, capture_cameras, pixel_ray, plane_mosaic, project, ray_at_height, wall_plane_points
    from .scan import mesh_points, save_png
    from .verify import look_through, restore_camera, scene_objects_report, viewport_shading
except ImportError:  # plain Python (tests, tooling)
    from .builder import srgb, scale  # noqa: F401  (pure helpers)
    from .photos import pixel_ray, plane_mosaic, project, ray_at_height, wall_plane_points  # noqa: F401


def reload():
    """Re-import every submodule (after editing the package while Blender stays open)."""
    import sys

    for name in sorted([m for m in sys.modules if m.startswith(__name__ + ".")], reverse=True):
        importlib.reload(sys.modules[name])
    return importlib.reload(sys.modules[__name__])
