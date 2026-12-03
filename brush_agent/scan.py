"""Reading and analysing the raw Brush scan mesh.

Brush scans are phone reconstructions: voxel-like, axis-aligned stair steps, Z quantized to
~0.14-0.25 m, thousands of floating fragments, and limited depth (~4-5 m from the phone).
Fit structure from *points*, not faces:

* orientation from RANSAC lines on a wall-height band (optionally colour-filtered) —
  histogram/normal-based searches lock onto the voxel grid and report 0 deg;
* floor from low Z percentiles near the capture position (sanity: phone ~1.4-1.6 m above it);
* ceiling / soffit heights from Z percentiles in bands.

``mesh_points`` and ``save_png`` need Blender; everything else is pure numpy.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- Mesh & Image I/O
def mesh_points(obj=None, color_attr: str = "Col") -> tuple[np.ndarray, np.ndarray]:
    """World-space Z-up vertex positions (N,3) and linear RGB (N,3) from a GLB path or Blender object."""
    from pathlib import Path

    if isinstance(obj, (str, Path)):
        from .glb import load_glb_points

        return load_glb_points(obj, to_z_up=True)

    import bpy

    obj = obj or bpy.data.objects["BrushMesh"]
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(float)
    m = np.array(obj.matrix_world)
    co = co @ m[:3, :3].T + m[:3, 3]
    attr = me.color_attributes.get(color_attr)
    if attr is not None and attr.domain == "POINT":
        col = np.empty(n * 4, np.float32)
        attr.data.foreach_get("color", col)
        rgb = col.reshape(-1, 4)[:, :3].astype(float)
    else:
        rgb = np.full((n, 3), 0.5)
    return co, rgb


def save_png(img: np.ndarray, path: str) -> str:
    """Save an (H,W,3|4) float [0..1] or uint8 image whose row 0 is the TOP of the picture."""
    from pathlib import Path

    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        mode = "RGBA" if arr.ndim == 3 and arr.shape[2] == 4 else "RGB"
        Image.fromarray(arr[:, :, :4] if mode == "RGBA" else arr[:, :, :3], mode=mode).save(dest, format="PNG")
    except ImportError:
        import struct
        import zlib

        h, w = arr.shape[:2]
        channels = 4 if (arr.ndim == 3 and arr.shape[2] == 4) else 3
        color_type = 6 if channels == 4 else 2
        raw_rows = b"".join(b"\x00" + arr[y, :, :channels].tobytes() for y in range(h))

        def _chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows, 6)) + _chunk(b"IEND", b"")
        dest.write_bytes(png)
    return str(dest)


# ---------------------------------------------------------------- analysis
def ransac_lines(
    xy: np.ndarray,
    n_lines: int = 4,
    tol: float = 0.1,
    min_len: float = 1.0,
    iters: int = 3000,
    seed: int = 0,
) -> list[dict]:
    """Sequential RANSAC for 2D lines (walls seen from above).

    Returns dicts with ``angle_deg`` (0-180), ``p0``/``p1`` (2-98 percentile extent along the line),
    ``center``, ``direction``, ``inliers`` (indices into ``xy``). Parallel duplicates a few cm apart
    are usually voxel staircase artifacts of one wall — check colours before trusting them.
    """
    xy = np.asarray(xy, float)
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(xy))
    out: list[dict] = []
    for _ in range(n_lines):
        if len(remaining) < 10:
            break
        best = None
        for _ in range(iters):
            i, j = rng.choice(remaining, 2, replace=False)
            d = xy[j] - xy[i]
            length = np.linalg.norm(d)
            if length < min_len:
                continue
            nrm = np.array([-d[1], d[0]]) / length
            inl = remaining[np.abs((xy[remaining] - xy[i]) @ nrm) < tol]
            if best is None or len(inl) > len(best):
                best = inl
        if best is None:
            break
        q = xy[best]
        mu = q.mean(0)
        _, _, vt = np.linalg.svd(q - mu)
        direction = vt[0]
        t = (q - mu) @ direction
        out.append(
            dict(
                angle_deg=float(np.degrees(np.arctan2(direction[1], direction[0])) % 180),
                p0=mu + direction * np.percentile(t, 2),
                p1=mu + direction * np.percentile(t, 98),
                center=mu,
                direction=direction,
                inliers=best,
            )
        )
        remaining = np.setdiff1d(remaining, best)
    return out


def min_area_rect_angle(xy: np.ndarray, step: float = 0.25, pct: tuple[float, float] = (1, 99)) -> tuple[float, float]:
    """Angle (deg, 0-90) of the robust minimum-area bounding rectangle, and that area.

    Often ambiguous on scans (flat minimum over 10+ degrees) — use as a cross-check only.
    """
    xy = np.asarray(xy, float)
    best = (np.inf, 0.0)
    for deg in np.arange(0, 90, step):
        t = np.radians(deg)
        r = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        p = xy @ r.T
        lo, hi = np.percentile(p, pct[0], axis=0), np.percentile(p, pct[1], axis=0)
        area = float(np.prod(hi - lo))
        if area < best[0]:
            best = (area, float(deg))
    return best[1], best[0]


def dense_mask(xyz: np.ndarray, voxel: float = 0.25, min_count: int = 4) -> np.ndarray:
    """True for points in voxels with >= min_count points (drops floaters)."""
    keys = np.floor(np.asarray(xyz) / voxel).astype(np.int64)
    _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return cnt[inv.ravel()] >= min_count


def band_percentiles(values: np.ndarray, keys: np.ndarray, edges, q=(50, 90), min_n: int = 20) -> list[tuple]:
    """Percentiles of ``values`` in bins of ``keys`` — e.g. ceiling height vs distance from a wall."""
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (keys >= a) & (keys < b)
        if m.sum() >= min_n:
            rows.append((float(a), float(b), int(m.sum()), *[float(np.percentile(values[m], qq)) for qq in q]))
    return rows


def raster(
    u: np.ndarray,
    v: np.ndarray,
    rgb: np.ndarray,
    extent: tuple[float, float, float, float],
    res: float = 0.05,
    order: np.ndarray | None = None,
    gain: float = 1.5,
    grid: float | None = 1.0,
) -> np.ndarray:
    """Scatter points into an image (row 0 = max ``v``), e.g. a plan (u=x, v=y) or an elevation (u=x, v=z).

    ``order`` sorts the draw (later points win) — pass ``-depth`` so near points cover far ones.
    Grid lines every ``grid`` m (brighter at multiples of 5 and at 0) help reading coordinates.
    """
    u0, u1, v0, v1 = extent
    w = int(round((u1 - u0) / res))
    h = int(round((v1 - v0) / res))
    img = np.zeros((h, w, 3), np.float32)
    iu = ((np.asarray(u) - u0) / res).astype(int)
    iv = ((v1 - np.asarray(v)) / res).astype(int)
    ok = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    idx = np.nonzero(ok)[0]
    if order is not None:
        idx = idx[np.argsort(np.asarray(order)[idx])]
    img[iv[idx], iu[idx]] = np.clip(np.asarray(rgb)[idx] * gain, 0, 1)
    if grid:
        for g in np.arange(np.ceil(u0 / grid) * grid, u1, grid):
            x = int(round((g - u0) / res))
            if 0 <= x < w:
                img[:, x, 0] = np.maximum(img[:, x, 0], 0.9 if abs(g) < 1e-6 else (0.55 if round(g) % 5 == 0 else 0.3))
        for g in np.arange(np.ceil(v0 / grid) * grid, v1, grid):
            y = int(round((v1 - g) / res))
            if 0 <= y < h:
                img[y, :, 1] = np.maximum(img[y, :, 1], 0.9 if abs(g) < 1e-6 else (0.55 if round(g) % 5 == 0 else 0.3))
    return img
