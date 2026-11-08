"""Checking the rebuild against the photos.

The strongest check: look through a capture camera and compare with that photo. With the MCP
``look`` tool, ``mode="camera"`` renders through ``scene.camera`` — so switch it, look, restore.

The user may be stepping through captures in the Brush panel while you work (that also sets
``scene.camera``), so always save and restore it.
"""

from __future__ import annotations

_KEY = "brush_agent_prev_camera"


def look_through(camera_name: str) -> str:
    """Make ``camera_name`` the scene camera, remembering the user's camera (first call only)."""
    import bpy

    sc = bpy.context.scene
    if _KEY not in sc:
        sc[_KEY] = sc.camera.name if sc.camera else ""
    sc.camera = bpy.data.objects[camera_name]
    return camera_name


def restore_camera() -> str | None:
    import bpy

    sc = bpy.context.scene
    prev = sc.get(_KEY)
    if prev is not None:
        cam = bpy.data.objects.get(prev)
        if cam is not None:
            sc.camera = cam
        del sc[_KEY]
    return sc.camera.name if sc.camera else None


def viewport_shading(kind: str = "MATERIAL", color_type: str | None = None) -> None:
    """Set every 3D viewport's shading. ``kind="SOLID", color_type="VERTEX"`` shows raw scan colours."""
    import bpy

    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            s = area.spaces.active.shading
            s.type = kind
            if color_type:
                s.color_type = color_type


def scene_objects_report() -> dict:
    """What exists besides BrushMesh / capture cameras — should be nothing you created."""
    import bpy

    others = sorted(o.name for o in bpy.data.objects if o.name != "BrushMesh" and not o.name.startswith("BrushCam"))
    me = bpy.data.objects["BrushMesh"].data
    return dict(
        brushmesh=dict(verts=len(me.vertices), faces=len(me.polygons), materials=[m.name for m in me.materials if m]),
        other_objects=others,
        backups=[m.name for m in bpy.data.meshes if m.use_fake_user],
    )
