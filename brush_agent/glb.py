"""Pure-Python/NumPy GLB 2.0 I/O, coordinate conversion, inspection, and preview rendering.

Brush stores meshes in glTF 2.0 right-handed **+Y up** metric coordinates with per-vertex
sRGB colors (``COLOR_0``, normalized ``uint8`` RGBA). Internally, ``brush_agent``
(``RoomFrame``, ``scan``, ``fastpass``, ``MeshBuilder``) operates in right-handed **+Z up**
metric coordinates:

    Brush (+Y up) (x, y, z)  -->  Z-up (x, -z, y)
    Z-up          (x, y, z)  -->  Brush (+Y up) (x, z, -y)

Both transforms are proper rotations (det = +1), so triangle winding is preserved.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_GLTF_MAGIC = 0x46546C67  # b"glTF"
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942   # b"BIN\0"

_COMPONENT_DTYPES: dict[int, np.dtype] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def y_up_to_z_up(xyz: np.ndarray) -> np.ndarray:
    """Brush/glTF +Y-up (N,3) -> internal +Z-up (N,3)."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(-1, 3)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = -arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def z_up_to_y_up(xyz: np.ndarray) -> np.ndarray:
    """Internal +Z-up (N,3) -> Brush/glTF +Y-up (N,3)."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(-1, 3)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


def linear_to_srgb_u8(rgb: np.ndarray) -> np.ndarray:
    """Linear float RGB [0..1] (N,3) -> sRGB uint8 [0..255] (N,3)."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)
    return np.round(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def srgb_u8_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    """sRGB uint8 [0..255] (N,3) -> linear float64 [0..1] (N,3)."""
    c = np.clip(np.asarray(rgb_u8, dtype=np.float64) / 255.0, 0.0, 1.0)
    return np.where(c > 0.04045, np.power((c + 0.055) / 1.055, 2.4), c / 12.92)


@dataclass
class GLBMesh:
    """Triangulated mesh with per-vertex colors.

    ``vertices``: (N, 3) float64 positions (in Z-up when ``z_up=True``, else Y-up).
    ``faces``:    (M, 3) int32 triangle indices.
    ``colors``:   (N, 3) float64 linear RGB in [0, 1].
    """

    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    z_up: bool = True


def is_valid_glb(path_or_bytes: str | Path | bytes) -> bool:
    """Quick structural check for a complete binary glTF 2.0 header and length."""
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes)
        if not p.is_file():
            return False
        raw = p.read_bytes()
    else:
        raw = path_or_bytes
    if len(raw) < 20:
        return False
    magic, version, length = struct.unpack_from("<III", raw, 0)
    return magic == _GLTF_MAGIC and version == 2 and length == len(raw)


def _read_accessor(gltf: dict[str, Any], bin_data: bytes, index: int) -> np.ndarray:
    acc = gltf["accessors"][index]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = _COMPONENT_DTYPES[int(acc["componentType"])]
    comps = _TYPE_COUNTS[str(acc["type"])]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or (dtype.itemsize * comps))
    elem_bytes = dtype.itemsize * comps
    if stride == elem_bytes:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * comps, offset=offset)
        return arr.reshape((count, comps)) if comps > 1 else arr.copy()
    out = np.empty((count, comps), dtype=dtype)
    for i in range(count):
        start = offset + i * stride
        out[i] = np.frombuffer(bin_data, dtype=dtype, count=comps, offset=start)
    return out if comps > 1 else out[:, 0]


def _node_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = node["scale"]
        m = np.diag([sx, sy, sz, 1.0]) @ m
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        m = rot @ m
    if "translation" in node:
        tx, ty, tz = node["translation"]
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = [tx, ty, tz]
        m = t @ m
    return m


def _collect_node_transforms(gltf: dict[str, Any]) -> list[tuple[int, np.ndarray]]:
    nodes = gltf.get("nodes") or []
    if not nodes:
        return [(i, np.eye(4, dtype=np.float64)) for i in range(len(gltf.get("meshes") or []))]
    scenes = gltf.get("scenes") or []
    scene_idx = int(gltf.get("scene", 0))
    roots = scenes[scene_idx].get("nodes", []) if scene_idx < len(scenes) else list(range(len(nodes)))
    out: list[tuple[int, np.ndarray]] = []

    def walk(idx: int, parent: np.ndarray) -> None:
        node = nodes[idx]
        world = parent @ _node_matrix(node)
        if "mesh" in node:
            out.append((int(node["mesh"]), world))
        for child in node.get("children") or []:
            walk(int(child), world)

    for r in roots:
        walk(int(r), np.eye(4, dtype=np.float64))
    return out


def read_glb(path: str | Path, *, to_z_up: bool = True) -> GLBMesh:
    """Load a binary GLB file into a single triangulated :class:`GLBMesh`."""
    raw = Path(path).read_bytes()
    if len(raw) < 20:
        raise ValueError(f"Invalid GLB (too short): {path}")
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != _GLTF_MAGIC or version != 2:
        raise ValueError(f"Not a glTF 2.0 binary file: {path}")
    if total_len > len(raw):
        raise ValueError(f"Truncated GLB file ({len(raw)} < {total_len}): {path}")

    pos = 12
    gltf: dict[str, Any] | None = None
    bin_data = b""
    while pos + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
        pos += 8
        chunk = raw[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == _CHUNK_JSON:
            gltf = json.loads(chunk.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_data = chunk
    if gltf is None:
        raise ValueError(f"GLB missing JSON chunk: {path}")

    meshes = gltf.get("meshes") or []
    materials = gltf.get("materials") or []
    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    v_offset = 0

    for mesh_idx, world in _collect_node_transforms(gltf):
        if mesh_idx < 0 or mesh_idx >= len(meshes):
            continue
        rot_scale = world[:3, :3]
        trans = world[:3, 3]
        for prim in meshes[mesh_idx].get("primitives") or []:
            mode = int(prim.get("mode", 4))
            if mode != 4:  # triangles only
                continue
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            raw_pos = _read_accessor(gltf, bin_data, int(attrs["POSITION"])).astype(np.float64)
            n_verts = len(raw_pos)
            if n_verts == 0:
                continue
            world_pos = raw_pos @ rot_scale.T + trans

            if "indices" in prim:
                idx = _read_accessor(gltf, bin_data, int(prim["indices"])).astype(np.int32).ravel()
                tris = idx[: (len(idx) // 3) * 3].reshape(-1, 3)
            else:
                tris = np.arange((n_verts // 3) * 3, dtype=np.int32).reshape(-1, 3)

            if "COLOR_0" in attrs:
                raw_col = _read_accessor(gltf, bin_data, int(attrs["COLOR_0"]))
                rgb = raw_col[:, :3] if raw_col.ndim == 2 else np.full((n_verts, 3), 204, dtype=np.uint8)
                if rgb.dtype == np.uint8:
                    cols_lin = srgb_u8_to_linear(rgb)
                elif rgb.dtype == np.uint16:
                    cols_lin = srgb_u8_to_linear((rgb >> 8).astype(np.uint8))
                else:
                    cols_lin = np.clip(rgb.astype(np.float64), 0.0, 1.0)
            else:
                mat_idx = prim.get("material")
                factor = None
                if mat_idx is not None and 0 <= int(mat_idx) < len(materials):
                    pbr = materials[int(mat_idx)].get("pbrMetallicRoughness") or {}
                    factor = pbr.get("baseColorFactor")
                base = np.asarray(factor[:3], dtype=np.float64) if factor else np.array([0.6, 0.6, 0.6], dtype=np.float64)
                cols_lin = np.broadcast_to(np.clip(base, 0.0, 1.0), (n_verts, 3)).copy()

            all_v.append(world_pos)
            all_c.append(cols_lin)
            all_f.append(tris + v_offset)
            v_offset += n_verts

    if not all_v:
        return GLBMesh(
            vertices=np.zeros((0, 3), dtype=np.float64),
            faces=np.zeros((0, 3), dtype=np.int32),
            colors=np.zeros((0, 3), dtype=np.float64),
            z_up=to_z_up,
        )

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    colors = np.concatenate(all_c, axis=0)
    if to_z_up:
        verts = y_up_to_z_up(verts)
    return GLBMesh(vertices=verts, faces=faces, colors=colors, z_up=to_z_up)


def write_glb_bytes(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    from_z_up: bool = True,
    colors_linear: bool = True,
) -> bytes:
    """Serialize triangulated geometry + per-vertex colors to binary glTF 2.0 (Y-up, meters)."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.uint32).reshape(-1, 3)
    n = len(verts)
    m = len(tris)

    if n == 0 or m == 0:
        doc: dict[str, Any] = {"asset": {"version": "2.0", "generator": "brush-agent"}, "scene": 0, "scenes": [{}]}
        js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js)
        return struct.pack("<III", _GLTF_MAGIC, 2, total) + struct.pack("<II", len(js), _CHUNK_JSON) + js

    if from_z_up:
        verts = z_up_to_y_up(verts)
    v32 = verts.astype("<f4")

    if colors is None:
        rgb_u8 = np.full((n, 3), 204, dtype=np.uint8)
    else:
        col_arr = np.asarray(colors)
        if col_arr.dtype == np.uint8:
            rgb_u8 = col_arr[:, :3].astype(np.uint8)
        elif colors_linear:
            rgb_u8 = linear_to_srgb_u8(col_arr[:, :3])
        else:
            rgb_u8 = np.round(np.clip(col_arr[:, :3], 0.0, 1.0) * 255.0).astype(np.uint8)

    rgba_u8 = np.concatenate([rgb_u8, np.full((n, 1), 255, dtype=np.uint8)], axis=1)
    positions = v32.tobytes()
    color_bytes = rgba_u8.tobytes()
    indices = tris.astype("<u4").tobytes()
    blob = positions + color_bytes + indices

    lo = v32.min(axis=0).astype(float).tolist()
    hi = v32.max(axis=0).astype(float).tolist()
    doc = {
        "asset": {"version": "2.0", "generator": "brush-agent"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2, "material": 0, "mode": 4}]}
        ],
        "materials": [
            {
                "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1},
                "doubleSided": True,
            }
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3", "min": lo, "max": hi},
            {"bufferView": 1, "componentType": 5121, "normalized": True, "count": n, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5125, "count": m * 3, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions), "target": 34962},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(color_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(positions) + len(color_bytes), "byteLength": len(indices), "target": 34963},
        ],
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return (
        struct.pack("<III", _GLTF_MAGIC, 2, total)
        + struct.pack("<II", len(js), _CHUNK_JSON)
        + js
        + struct.pack("<II", len(blob), _CHUNK_BIN)
        + blob
    )


def write_glb(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    from_z_up: bool = True,
    colors_linear: bool = True,
) -> dict[str, Any]:
    """Write a binary GLB file to ``path`` and return basic mesh statistics."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = write_glb_bytes(vertices, faces, colors, from_z_up=from_z_up, colors_linear=colors_linear)
    dest.write_bytes(raw)
    return {
        "path": str(dest),
        "bytes": len(raw),
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
    }


def write_ply_bytes(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    from_z_up: bool = True,
    colors_linear: bool = True,
) -> bytes:
    """Serialize triangulated geometry + per-vertex sRGB colors to Brush-compatible Y-up binary little-endian PLY."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    n, m = len(verts), len(tris)
    if from_z_up and n > 0:
        verts = z_up_to_y_up(verts)
    if colors is None:
        rgb_u8 = np.full((n, 3), 204, dtype=np.uint8)
    else:
        col_arr = np.asarray(colors)
        if col_arr.dtype == np.uint8:
            rgb_u8 = col_arr[:, :3].astype(np.uint8)
        elif colors_linear:
            rgb_u8 = linear_to_srgb_u8(col_arr[:, :3])
        else:
            rgb_u8 = np.round(np.clip(col_arr[:, :3], 0.0, 1.0) * 255.0).astype(np.uint8)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {m}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    v_arr = np.empty(n, dtype=v_dtype)
    if n > 0:
        v32 = verts.astype("<f4")
        v_arr["x"], v_arr["y"], v_arr["z"] = v32[:, 0], v32[:, 1], v32[:, 2]
        v_arr["r"], v_arr["g"], v_arr["b"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]

    f_dtype = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_arr = np.empty(m, dtype=f_dtype)
    if m > 0:
        f_arr["cnt"] = 3
        f_arr["i0"], f_arr["i1"], f_arr["i2"] = tris[:, 0], tris[:, 1], tris[:, 2]

    return header + v_arr.tobytes() + f_arr.tobytes()


def glb_to_ply_bytes(path: str | Path) -> bytes:
    """Convert a binary GLB file directly to Brush Y-up binary PLY bytes."""
    mesh = read_glb(path, to_z_up=False)
    return write_ply_bytes(mesh.vertices, mesh.faces, mesh.colors, from_z_up=False, colors_linear=True)


def load_glb_points(path: str | Path, *, to_z_up: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Convenience loader returning ``(xyz, rgb_linear)`` directly from a GLB file."""
    mesh = read_glb(path, to_z_up=to_z_up)
    return mesh.vertices, mesh.colors


def inspect_glb(path: str | Path) -> dict[str, Any]:
    """Return a compact JSON-serializable summary of a GLB file."""
    p = Path(path)
    mesh_z = read_glb(p, to_z_up=True)
    mesh_y = read_glb(p, to_z_up=False)
    n_v = len(mesh_z.vertices)
    n_f = len(mesh_z.faces)
    if n_v == 0:
        return {
            "path": str(p),
            "bytes": p.stat().st_size,
            "vertices": 0,
            "faces": 0,
            "bounds_y_up": None,
            "bounds_z_up": None,
            "size_m": [0.0, 0.0, 0.0],
        }
    lo_y, hi_y = mesh_y.vertices.min(axis=0), mesh_y.vertices.max(axis=0)
    lo_z, hi_z = mesh_z.vertices.min(axis=0), mesh_z.vertices.max(axis=0)
    return {
        "path": str(p),
        "bytes": p.stat().st_size,
        "vertices": n_v,
        "faces": n_f,
        "bounds_y_up": {"min": [round(float(v), 4) for v in lo_y], "max": [round(float(v), 4) for v in hi_y]},
        "bounds_z_up": {"min": [round(float(v), 4) for v in lo_z], "max": [round(float(v), 4) for v in hi_z]},
        "size_m": [round(float(v), 4) for v in (hi_z - lo_z)],
        "median_rgb_srgb": [int(v) for v in linear_to_srgb_u8(np.median(mesh_z.colors, axis=0, keepdims=True))[0]],
    }


def inspect_components(path: str | Path, max_components: int = 20) -> list[dict[str, Any]]:
    """Return connected mesh components (Z-up bounds, size, vertex count, median sRGB color).

    Useful for scene-editing tasks (identifying floor, walls, furniture, clutter).
    Returns an empty list if the mesh is a huge point-cloud-like soup (>25k faces).
    """
    mesh = read_glb(path, to_z_up=True)
    n_v = len(mesh.vertices)
    n_f = len(mesh.faces)
    if n_v == 0 or n_f == 0 or n_f > 25_000:
        return []

    parent = list(range(n_v))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for tri in mesh.faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        union(a, b)
        union(b, c)

    groups: dict[int, list[int]] = {}
    for i in range(n_v):
        groups.setdefault(find(i), []).append(i)

    # Disconnected triangle-soup / point-cloud scans have hundreds of tiny fragments;
    # return [] so callers treat them as a noisy scan rather than clean CAD components.
    if len(groups) > 50 and (n_v / len(groups)) < 12.0:
        return []

    # Sort largest components first
    ordered = sorted(groups.values(), key=len, reverse=True)
    out: list[dict[str, Any]] = []
    for idx, v_ids in enumerate(ordered[:max_components]):
        pts = mesh.vertices[v_ids]
        cols = mesh.colors[v_ids]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        med_rgb = linear_to_srgb_u8(np.median(cols, axis=0, keepdims=True))[0]
        out.append(
            {
                "id": idx,
                "vertices": len(v_ids),
                "bounds_z_up": {
                    "min": [round(float(v), 3) for v in lo],
                    "max": [round(float(v), 3) for v in hi],
                },
                "size_m": [round(float(v), 3) for v in (hi - lo)],
                "median_rgb_srgb": [int(v) for v in med_rgb],
            }
        )
    return out


def slice_clusters(
    xyz: np.ndarray,
    z0: float,
    z1: float,
    *,
    cell: float | None = None,
    min_points: int = 8,
    max_clusters: int = 12,
) -> list[dict[str, Any]]:
    """Find 2D XY connected point clusters within height band ``[z0, z1]`` (Z-up meters).

    Works for any 3D object or scene (table legs, chair armrests, shelves, lamp stems, columns).
    """
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return []
    sub = pts[(pts[:, 2] >= float(z0)) & (pts[:, 2] <= float(z1))]
    if len(sub) < min_points:
        return []

    lo_xy = np.percentile(sub[:, :2], 1, axis=0)
    hi_xy = np.percentile(sub[:, :2], 99, axis=0)
    span = max(float(np.max(hi_xy - lo_xy)), 0.05)
    c = float(cell) if cell is not None else max(0.025, min(0.15, span / 28.0))

    gx = np.floor((sub[:, 0] - lo_xy[0]) / c).astype(np.int64)
    gy = np.floor((sub[:, 1] - lo_xy[1]) / c).astype(np.int64)
    w = int(gx.max()) + 1
    h = int(gy.max()) + 1
    if w <= 0 or h <= 0 or w * h > 400_000:
        lo, hi = np.percentile(sub, 2, axis=0), np.percentile(sub, 98, axis=0)
        return [
            {
                "x0": round(float(lo[0]), 3),
                "x1": round(float(hi[0]), 3),
                "y0": round(float(lo[1]), 3),
                "y1": round(float(hi[1]), 3),
                "z0": round(float(lo[2]), 3),
                "z1": round(float(hi[2]), 3),
                "count": int(len(sub)),
            }
        ]

    occ: dict[tuple[int, int], list[int]] = {}
    for idx, (ix, iy) in enumerate(zip(gx.tolist(), gy.tolist())):
        if 0 <= ix < w and 0 <= iy < h:
            occ.setdefault((ix, iy), []).append(idx)

    visited: set[tuple[int, int]] = set()
    clusters: list[dict[str, Any]] = []
    for key in occ:
        if key in visited:
            continue
        stack = [key]
        visited.add(key)
        pt_indices: list[int] = []
        while stack:
            cx, cy = stack.pop()
            pt_indices.extend(occ[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in occ and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if len(pt_indices) < min_points:
            continue
        cp = sub[pt_indices]
        lo, hi = np.percentile(cp, 2, axis=0), np.percentile(cp, 98, axis=0)
        clusters.append(
            {
                "x0": round(float(lo[0]), 3),
                "x1": round(float(hi[0]), 3),
                "y0": round(float(lo[1]), 3),
                "y1": round(float(hi[1]), 3),
                "z0": round(float(lo[2]), 3),
                "z1": round(float(hi[2]), 3),
                "count": int(len(pt_indices)),
            }
        )

    clusters.sort(key=lambda d: d["count"], reverse=True)
    return clusters[:max_clusters]


def inspect_point_cloud(path: str | Path, n_slices: int = 8) -> dict[str, Any]:
    """Domain-agnostic Z-slice & XY-cluster summary for any unstructured 3D point cloud or dense mesh."""
    from .scan import dense_mask

    mesh = read_glb(path, to_z_up=True)
    pts = mesh.vertices
    if len(pts) == 0:
        return {"height_slices": [], "is_room_scale": False}

    span_raw = float(np.max(np.percentile(pts, 99, axis=0) - np.percentile(pts, 1, axis=0)))
    if span_raw > 5.0 and len(pts) > 3000:
        mask = dense_mask(pts, voxel=0.25, min_count=4)
        core = pts[mask] if mask.sum() > 200 else pts
    else:
        core = pts

    lo, hi = np.percentile(core, 1, axis=0), np.percentile(core, 99, axis=0)
    size = hi - lo
    z_edges = np.linspace(float(lo[2]), float(hi[2]), n_slices + 1)
    slices: list[dict[str, Any]] = []
    for za, zb in zip(z_edges[:-1], z_edges[1:]):
        sub = core[(core[:, 2] >= za) & (core[:, 2] <= zb)]
        if len(sub) < 10:
            continue
        slo, shi = np.percentile(sub, 2, axis=0), np.percentile(sub, 98, axis=0)
        clusts = slice_clusters(core, float(za), float(zb), min_points=max(10, len(sub) // 60), max_clusters=6)
        slices.append(
            {
                "z_range": [round(float(za), 3), round(float(zb), 3)],
                "count": int(len(sub)),
                "x_range": [round(float(slo[0]), 3), round(float(shi[0]), 3)],
                "y_range": [round(float(slo[1]), 3), round(float(shi[1]), 3)],
                "clusters": [
                    {"x": [c["x0"], c["x1"]], "y": [c["y0"], c["y1"]], "n": c["count"]} for c in clusts
                ],
            }
        )

    is_room_scale = bool(max(float(size[0]), float(size[1])) >= 3.5 and float(size[2]) >= 2.0)
    return {
        "core_bounds_z_up": {
            "min": [round(float(v), 3) for v in lo],
            "max": [round(float(v), 3) for v in hi],
        },
        "core_size_m": [round(float(v), 3) for v in size],
        "is_room_scale": is_room_scale,
        "height_slices": slices,
    }


def render_preview(glb_path: str | Path, out_path: str | Path, size: int = 320) -> str:
    """Render a fast 2x2 orthographic multi-view preview PNG (plan, front, side, iso) using pure NumPy + PIL."""
    from .scan import raster, save_png

    mesh = read_glb(glb_path, to_z_up=True)
    pts = mesh.vertices
    rgb = np.clip(mesh.colors, 0.0, 1.0)
    if len(pts) == 0:
        img = np.zeros((size * 2, size * 2, 3), dtype=np.float32)
        return save_png(img, str(out_path))

    # Subsample if huge so preview stays instant
    if len(pts) > 80_000:
        idx = np.linspace(0, len(pts) - 1, 80_000, dtype=int)
        pts, rgb = pts[idx], rgb[idx]

    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    center = 0.5 * (lo + hi)
    span = max(float(np.max(hi - lo)), 0.5) * 1.15
    half = span / 2.0
    res = span / max(size, 64)
    p = pts - center

    def _panel(u: np.ndarray, v: np.ndarray, depth: np.ndarray) -> np.ndarray:
        raw = raster(u, v, rgb, (-half, half, -half, half), res=res, order=depth, gain=1.2, grid=1.0)
        # Fit exactly to (size, size, 3)
        out = np.zeros((size, size, 3), dtype=np.float32)
        h, w = min(size, raw.shape[0]), min(size, raw.shape[1])
        out[:h, :w] = raw[:h, :w]
        return out

    # Top-down plan (X, Y, depth=+Z)
    p_top = _panel(p[:, 0], p[:, 1], p[:, 2])
    # Front elevation (X, Z, depth=-Y)
    p_front = _panel(p[:, 0], p[:, 2], -p[:, 1])
    # Side elevation (Y, Z, depth=+X)
    p_side = _panel(p[:, 1], p[:, 2], p[:, 0])
    # Isometric 3/4 view
    yaw, pitch = np.radians(35.0), np.radians(28.0)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rx = p[:, 0] * cy - p[:, 1] * sy
    ry = p[:, 0] * sy + p[:, 1] * cy
    rz = p[:, 2]
    iu = rx
    iv = rz * cp - ry * sp
    id_ = ry * cp + rz * sp
    p_iso = _panel(iu, iv, -id_)

    top_row = np.concatenate([p_top, p_iso], axis=1)
    bot_row = np.concatenate([p_front, p_side], axis=1)
    full = np.concatenate([top_row, bot_row], axis=0)
    return save_png(full, str(out_path))
