"""Capture photos: camera models, pixel <-> ray, and projecting photos onto a plane.

Facts about Brush captures (verified on real scans):

* Cameras are ``BrushCam.<kind>.<id>`` objects in the same world frame as BrushMesh, looking
  down local -Z (OpenGL convention), with custom props ``brush_photo_id``, ``brush_fov_deg``,
  ``brush_width``, ``brush_height``.
* ``brush_fov_deg`` is the VERTICAL field of view across the short side (sensor_fit VERTICAL).
  Photos download at 1024x768.
* Phones shoot portrait, so most captures have a camera "up" that is horizontal: the JPEG looks
  rotated 90 deg. Never infer directions from how the image looks — derive them from the camera
  matrix (image top = camera +Y, image right = camera +X).

Pixel convention here: ``x`` right, ``y`` from the BOTTOM (Blender image rows). Photo viewers
use y from the top: ``y_bottom = H - 1 - y_top``.
"""

from __future__ import annotations

import math

import numpy as np


def focal_px(fov_deg: float, height_px: int) -> float:
    return (height_px / 2) / math.tan(math.radians(fov_deg) / 2)


def project(points: np.ndarray, cam_matrix: np.ndarray, fov_deg: float, width: int, height: int):
    """World points (N,3) -> pixel x, y (bottom-up) and a validity mask (in front & in frame)."""
    m = np.asarray(cam_matrix, float)
    pc = (np.asarray(points, float) - m[:3, 3]) @ m[:3, :3]  # camera-space coordinates
    depth = -pc[:, 2]
    front = depth > 1e-3
    f = focal_px(fov_deg, height)
    safe = np.where(front, depth, 1.0)
    x = width / 2 + f * pc[:, 0] / safe
    y = height / 2 + f * pc[:, 1] / safe
    ok = front & (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    return x, y, ok


def pixel_ray(cam_matrix: np.ndarray, fov_deg: float, width: int, height: int, x: float, y_top: float):
    """World-space ray (origin, unit direction) through a pixel given in photo-viewer coords (y from top).

    Use it to locate objects seen in a photo: intersect with the floor (z = floor + object height)
    or with a fitted wall plane.
    """
    m = np.asarray(cam_matrix, float)
    f = focal_px(fov_deg, height)
    d_cam = np.array([(x - width / 2) / f, ((height / 2) - y_top) / f, -1.0])
    d = m[:3, :3] @ d_cam
    return m[:3, 3].copy(), d / np.linalg.norm(d)


def ray_at_height(origin: np.ndarray, direction: np.ndarray, z: float) -> np.ndarray | None:
    if abs(direction[2]) < 1e-9:
        return None
    t = (z - origin[2]) / direction[2]
    return origin + t * direction if t > 0 else None


def plane_mosaic(
    cameras: list[dict],
    plane_points: np.ndarray,
    out_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Paint ``plane_points`` (H*W,3 world, row-major, row 0 = TOP) from the photos.

    ``cameras``: dicts with ``matrix`` (4x4 world), ``fov_deg``, ``pixels`` (H,W,3 bottom-up float).
    Each sample takes the camera that sees it closest to its image centre.
    Returns (image H,W,3 with row 0 = top, coverage mask H,W).
    """
    h, w = out_shape
    best = np.full(len(plane_points), np.inf)
    out = np.zeros((len(plane_points), 3), np.float32)
    for cam in cameras:
        px = cam["pixels"]
        ph, pw = px.shape[:2]
        x, y, ok = project(plane_points, cam["matrix"], cam["fov_deg"], pw, ph)
        score = np.hypot(x - pw / 2, y - ph / 2)
        upd = ok & (score < best)
        out[upd] = px[y[upd].astype(int), x[upd].astype(int), :3]
        best[upd] = score[upd]
    return out.reshape(h, w, 3), np.isfinite(best).reshape(h, w)


def wall_plane_points(frame, x_range, z_range, res: float, plane_y: float = 0.0) -> tuple[np.ndarray, tuple[int, int]]:
    """World points on the room plane y = plane_y covering x_range x z_range; row 0 = top (max z)."""
    xs = np.arange(x_range[0], x_range[1], res)
    zs = np.arange(z_range[1], z_range[0], -res)
    xx, zz = np.meshgrid(xs, zs)
    room = np.stack([xx, np.full_like(xx, plane_y), zz], -1).reshape(-1, 3)
    return frame.to_world(room), (len(zs), len(xs))


# ---------------------------------------------------------------- Blender helpers
def capture_cameras():
    import bpy

    return sorted((o for o in bpy.data.objects if o.name.startswith("BrushCam") and o.type == "CAMERA"), key=lambda o: o.name)


def camera_dict(obj, photo_path: str | None = None) -> dict:
    """Camera model from a BrushCam object; loads the photo (bottom-up float pixels) if a path is given."""
    d = dict(
        name=obj.name,
        matrix=np.array(obj.matrix_world),
        fov_deg=float(obj.get("brush_fov_deg") or math.degrees(obj.data.angle)),
        photo_id=obj.get("brush_photo_id"),
    )
    if photo_path:
        d["pixels"] = load_image(photo_path)
    return d


def load_image(path: str) -> np.ndarray:
    """Load an image as bottom-up float32 RGB in [0, 1] (matching ``project()`` pixel coords)."""
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return arr[::-1].copy()
