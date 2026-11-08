"""Talking to the Brush Blender add-on (``brush_blender``, by Rush Automations).

The add-on owns sign-in, pull and publish. It keeps one object, ``BrushMesh`` (collection
``Brush``), imported from a Y-up PLY with a 90 deg X rotation: Brush ``(x, y, z)`` is Blender
``(x, -z, y)``. Capture cameras live in collection ``BrushPhotos``.

Publish (``bpy.ops.brush.publish``) uploads ``BrushMesh`` only: the *evaluated* mesh (modifiers
applied), fan-triangulated, with one sRGB colour per vertex taken from the active POINT/CORNER
colour attribute. Materials, UVs, textures, lights and other objects are NOT uploaded.

Publishing replaces the scan on the user's Brush account — only call :func:`publish` after the
user explicitly says to.
"""

from __future__ import annotations

import importlib
import os
import sys


def addon_ui():
    """The add-on's ``ui`` module (holds the signed-in client)."""
    for name in list(sys.modules):
        if name.endswith(".brush_blender") or name == "brush_blender":
            return importlib.import_module(name + ".ui")
    raise RuntimeError("Brush add-on is not enabled in Blender (look for 'Brush' in Preferences > Add-ons)")


def client():
    """Signed-in ``BrushClient`` (reuses the add-on's saved API key)."""
    import bpy

    ui = addon_ui()
    return ui._client or ui._ensure_client(bpy.context)


def scan_state() -> dict:
    """Current scan id/title, add-on status, and how many captures are loaded."""
    import bpy

    p = bpy.context.scene.brush
    titles = {i.scan_id: i.title for i in p.scan_items}
    return dict(
        scan_id=p.scan_id,
        title=titles.get(p.scan_id),
        status=p.status,
        signed_in_as=p.email or None,
        captures=[c.ident for c in p.capture_items],
        scans=[(i.scan_id, i.title, bool(i.has_mesh)) for i in p.scan_items],
    )


def download_captures(out_dir: str, size: int = 1024) -> list[dict]:
    """Download every capture photo of the current scan to ``out_dir/<photo id>.jpg``.

    Returns dicts with ``id``, ``path``, ``camera`` (BrushCam object name), ``fov_deg``.
    Run "Load captures" in the add-on first if the BrushCam objects are missing.
    """
    import bpy

    os.makedirs(out_dir, exist_ok=True)
    c = client()
    sid = bpy.context.scene.brush.scan_id
    cams = {o.get("brush_photo_id"): o.name for o in bpy.data.objects if o.name.startswith("BrushCam")}
    out = []
    for photo in c.list_photos(sid):
        path = os.path.join(out_dir, photo.id.replace("/", "_") + ".jpg")
        with open(path, "wb") as fh:
            fh.write(c.download_capture(sid, photo.id, size=size))
        out.append(dict(id=photo.id, path=path, camera=cams.get(photo.id), fov_deg=photo.fov_deg))
    return out


def backup_brushmesh(name: str | None = None) -> str:
    """Copy BrushMesh's mesh data to a fake-user datablock (no new object). Idempotent per name."""
    import bpy

    obj = bpy.data.objects["BrushMesh"]
    name = name or f"BrushMesh_backup_{(bpy.context.scene.brush.scan_id or 'scan')[:8]}"
    if name not in bpy.data.meshes:
        bk = obj.data.copy()
        bk.name = name
        bk.use_fake_user = True
    return name


def restore_brushmesh(name: str) -> None:
    """Swap BrushMesh's geometry back to a backup datablock (the backup stays intact)."""
    import bpy

    obj = bpy.data.objects["BrushMesh"]
    obj.data = bpy.data.meshes[name].copy()
    obj.data.name = "BrushMesh"


def _view3d_override():
    import bpy

    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                return dict(window=window, screen=window.screen, area=area, region=region)
    return None


def publish(confirm: bool = False):
    """Run the add-on's Publish. Requires ``confirm=True`` — get the user's go-ahead first."""
    import bpy

    if not confirm:
        raise PermissionError("Publishing replaces the scan on the user's Brush account; pass confirm=True only after they approve.")
    ov = _view3d_override()
    if ov:
        with bpy.context.temp_override(**ov):
            return bpy.ops.brush.publish()
    return bpy.ops.brush.publish()
