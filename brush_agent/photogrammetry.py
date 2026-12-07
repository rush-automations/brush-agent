"""Pure-NumPy single/multi-view interior photogrammetry & material-palette analyzer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import ExifTags, Image

_EXIF_NAMES = {k: v for k, v in ExifTags.TAGS.items()}


def _read_exif_fov(img: Image.Image, width: int, height: int) -> dict[str, Any]:
    """Extract camera EXIF focal metadata and estimate HFOV/VFOV in degrees."""
    meta: dict[str, Any] = {}
    focal_35: float | None = None
    focal_mm: float | None = None
    try:
        exif = img.getexif()
        if exif:
            for tag_id, val in exif.items():
                name = _EXIF_NAMES.get(tag_id)
                if name in {"Make", "Model"} and val:
                    meta[name.lower()] = str(val).strip()
                elif name == "FocalLengthIn35mmFilm" and val:
                    focal_35 = float(val)
                elif name == "FocalLength" and val:
                    focal_mm = float(val)
    except Exception:
        pass

    aspect = width / max(1, height)
    if focal_35 and focal_35 > 1.0:
        # 36 mm full-frame horizontal sensor width
        hfov = math.degrees(2.0 * math.atan(18.0 / focal_35))
        source = "exif_35mm"
    elif focal_mm and focal_mm > 1.0:
        # Assume typical smartphone ~6.4 mm equivalent horizontal sensor when 35mm missing
        hfov = float(np.clip(math.degrees(2.0 * math.atan(3.2 / focal_mm)), 35.0, 105.0))
        source = "exif_focal_approx"
    else:
        hfov = 65.0 if aspect >= 1.15 else 54.0
        source = "default_interior"

    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) / max(0.25, aspect)))
    return {
        **meta,
        "hfov_deg": round(hfov, 1),
        "vfov_deg": round(vfov, 1),
        "fov_source": source,
    }


def _top_quantized_colors(band_rgb: np.ndarray, k: int = 3) -> list[list[int]]:
    """Return top-k distinct representative sRGB [r,g,b] colors via 5-bit histogram binning."""
    flat = band_rgb.reshape(-1, 3)
    if len(flat) == 0:
        return []
    # Quantize to 5-bit bins (32^3 = 32768 buckets)
    q = (flat >> 3).astype(np.int32)
    keys = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)

    picked: list[np.ndarray] = []
    for idx in order:
        key = int(uniq[idx])
        c = np.array([((key >> 10) & 31) * 8 + 4, ((key >> 5) & 31) * 8 + 4, (key & 31) * 8 + 4], dtype=np.int32)
        # Keep colors separated by >= 28 Euclidean RGB units so distinct materials surface
        if all(float(np.linalg.norm(c - p)) >= 28.0 for p in picked):
            mask = keys == key
            exact = np.median(flat[mask], axis=0).round().astype(np.int32)
            picked.append(exact)
            if len(picked) >= k:
                break
    return [[int(v) for v in col] for col in picked]


def _band_stats(rgb: np.ndarray, y0_frac: float, y1_frac: float, k: int = 3) -> dict[str, Any]:
    h = rgb.shape[0]
    y0 = max(0, min(h - 1, int(round(y0_frac * h))))
    y1 = max(y0 + 1, min(h, int(round(y1_frac * h))))
    band = rgb[y0:y1]
    med = np.median(band.reshape(-1, 3), axis=0).round().astype(int).tolist()
    return {
        "median_srgb": med,
        "palette_srgb": _top_quantized_colors(band, k=k),
    }


def _estimate_horizon_and_edges(rgb: np.ndarray) -> dict[str, Any]:
    """Compute Sobel edge orientation statistics and estimate horizon_y_frac."""
    # Downsample so max side <= 480 px
    h, w = rgb.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    if scale < 1.0:
        nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
    else:
        small = rgb.astype(np.float32)

    gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    # 3x3 Sobel gradients on interior pixels
    gx = (
        (gray[:-2, 2:] + 2.0 * gray[1:-1, 2:] + gray[2:, 2:])
        - (gray[:-2, :-2] + 2.0 * gray[1:-1, :-2] + gray[2:, :-2])
    ) / 8.0
    gy = (
        (gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:])
        - (gray[:-2, :-2] + 2.0 * gray[:-2, 1:-1] + gray[:-2, 2:])
    ) / 8.0
    mag = np.hypot(gx, gy)
    thresh = max(12.0, float(np.percentile(mag, 85)))
    strong = mag > thresh
    if not np.any(strong):
        return {
            "vertical_edge_fraction": 0.0,
            "oblique_edge_fraction": 0.0,
            "horizon_y_frac": 0.50,
            "estimated_ceiling_height_m": 4.2,
        }

    # Edge tangent angle relative to horizontal: gradient (gx, gy) is perpendicular to edge
    # Vertical architectural lines have |gy| << |gx| -> edge angle near 90 deg
    edge_angle = np.degrees(np.arctan2(np.abs(gx[strong]), np.abs(gy[strong]) + 1e-6))
    # edge_angle ~ 90 deg => vertical edge (|gx| >> |gy|), ~ 0 deg => horizontal edge
    vertical = edge_angle >= 78.0
    horizontal = edge_angle <= 12.0
    oblique = (~vertical) & (~horizontal)

    n_strong = int(strong.sum())
    vert_frac = float(vertical.sum()) / n_strong
    oblique_frac = float(oblique.sum()) / n_strong

    # Estimate horizon from the vertical distribution of converging oblique edges and pitch balance
    ys, xs = np.nonzero(strong)
    gh, gw = gx.shape
    y_norm = (ys + 1.0) / (gh + 2.0)

    # For oblique edges: lines above the horizon slope toward center-horizon, lines below slope opposite.
    # Weighted center of oblique edge density gives a stable first-order vanishing-band estimate.
    if np.any(oblique):
        ob_y = y_norm[oblique]
        ob_w = mag[strong][oblique]
        # Signed slope sign * (x - cx): converging perspective lines cross near horizon_y
        ob_gx = gx[strong][oblique]
        ob_gy = gy[strong][oblique]
        ob_x = (xs[oblique] + 1.0) / (gw + 2.0) - 0.5
        # Local line equation through (x - 0.5, y) with normal (ob_gx, ob_gy):
        # Intersection with central vertical axis x = 0.5 gives y_intercept = y + (ob_gx / ob_gy) * x_rel
        valid_gy = np.abs(ob_gy) > 2.0
        if np.any(valid_gy):
            y_int = ob_y[valid_gy] + (ob_gx[valid_gy] / ob_gy[valid_gy]) * ob_x[valid_gy]
            in_view = (y_int >= 0.15) & (y_int <= 0.85)
            if int(in_view.sum()) >= 20:
                horizon_y = float(np.median(y_int[in_view]))
            else:
                horizon_y = float(np.average(ob_y, weights=ob_w))
        else:
            horizon_y = float(np.average(ob_y, weights=ob_w))
    else:
        horizon_y = 0.50

    horizon_y = float(np.clip(horizon_y, 0.30, 0.70))
    # Standing photographer eye height ~ 1.55 m; ceiling sits above eye height proportional to upper-half span.
    # Also scale gently with vertical/horizontal framing ratio.
    aspect_factor = float(np.clip(h / max(1.0, float(w)), 0.65, 1.4))
    raw_ceiling = (1.55 / max(0.22, 1.0 - horizon_y)) * (0.85 + 0.35 * aspect_factor)
    est_ceiling = round(float(np.clip(raw_ceiling, 2.8, 7.5)), 2)

    return {
        "vertical_edge_fraction": round(vert_frac, 3),
        "oblique_edge_fraction": round(oblique_frac, 3),
        "horizon_y_frac": round(horizon_y, 3),
        "estimated_ceiling_height_m": est_ceiling,
    }


def analyze_photo(path: str | Path) -> dict[str, Any]:
    """Extract photogrammetric cues and height-band sRGB palettes from an interior photo."""
    p = Path(path)
    with Image.open(p) as im:
        exif_info = _read_exif_fov(im, im.width, im.height)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        w, h = im.size

    geom = _estimate_horizon_and_edges(rgb)

    upper = rgb[int(0.20 * h) : max(1, int(0.55 * h))]
    lum = 0.299 * upper[:, :, 0] + 0.587 * upper[:, :, 1] + 0.114 * upper[:, :, 2]
    bright_window_frac = round(float((lum > 225.0).mean()), 3)
    mean_lum = round(float((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).mean()), 1)

    return {
        "file": p.name,
        "width": w,
        "height": h,
        "aspect": round(w / max(1, h), 3),
        "camera": exif_info,
        "geometry": geom,
        "lighting": {
            "mean_luminance": mean_lum,
            "bright_window_fraction": bright_window_frac,
        },
        "bands": {
            "ceiling": _band_stats(rgb, 0.00, 0.22, k=3),
            "upper_walls": _band_stats(rgb, 0.22, 0.52, k=3),
            "furniture": _band_stats(rgb, 0.45, 0.76, k=3),
            "floor": _band_stats(rgb, 0.74, 1.00, k=3),
        },
    }


def analyze_photos(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Aggregate photogrammetric cues and palettes across one or more reference photos."""
    valid = [Path(p) for p in paths if Path(p).is_file()]
    if not valid:
        raise FileNotFoundError("No valid reference image files provided")
    per_photo = [analyze_photo(p) for p in valid]
    ceilings = [float(item["geometry"]["estimated_ceiling_height_m"]) for item in per_photo]
    horizons = [float(item["geometry"]["horizon_y_frac"]) for item in per_photo]
    bright_fracs = [float(item["lighting"]["bright_window_fraction"]) for item in per_photo]

    def _collect_band(band_name: str) -> dict[str, Any]:
        meds = np.array([item["bands"][band_name]["median_srgb"] for item in per_photo], dtype=float)
        pal: list[list[int]] = []
        for item in per_photo:
            for col in item["bands"][band_name]["palette_srgb"]:
                if all(np.linalg.norm(np.array(col) - np.array(p)) >= 24.0 for p in pal):
                    pal.append(col)
                    if len(pal) >= 4:
                        break
            if len(pal) >= 4:
                break
        return {
            "median_srgb": [int(round(v)) for v in np.median(meds, axis=0)],
            "palette_srgb": pal,
        }

    notes = []
    if max(bright_fracs) >= 0.12:
        notes.append("Strong daylight / bright window glazing detected on upper walls.")
    else:
        notes.append("Warm artificial / chandelier interior lighting detected.")

    return {
        "photo_count": len(per_photo),
        "estimated_ceiling_height_m": round(float(np.median(ceilings)), 2),
        "median_horizon_y_frac": round(float(np.median(horizons)), 3),
        "material_palette": {
            "ceiling": _collect_band("ceiling"),
            "upper_walls": _collect_band("upper_walls"),
            "furniture": _collect_band("furniture"),
            "floor": _collect_band("floor"),
        },
        "lighting_notes": " ".join(notes),
        "photos": per_photo,
    }
