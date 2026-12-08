"""Score completed 3DCodeBench outputs with official shape_chamfer.py, render
matched multi-angle previews of Reference GT vs. brush-agent Generated GLBs,
and build a self-contained Swiss-editorial preview page (`index.html`).

Safe to run while `run_3dcb_official.py` is still running on GPU (CPU-only).

Usage:
    .brush-bench-cache\\venv-cad\\Scripts\\python.exe scripts\\build_3dcb_preview.py
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brush_agent.glb import read_glb, y_up_to_z_up
from brush_agent.visual_bench import _rasterize_view, linear_to_srgb_u8

EVAL_DIR = REPO_ROOT / ".brush-bench-cache" / "public_evals" / "3dcb_eval"
DATA_ROOT = EVAL_DIR / "data"
RESULTS_ROOT = EVAL_DIR / "results" / "text_to_3D"
MODEL_SLUG = "brush-agent-bonsai2-27b"
CHAMFER_SCRIPT = REPO_ROOT / ".brush-bench-cache" / "public_evals" / "3dcodebench" / "metrics" / "shape_chamfer.py"
SLICE_PATH = EVAL_DIR / "slice_30.json"
OUT_DIR = EVAL_DIR / "preview"


def _load_mesh_for_render(
    glb_path: Path,
    *,
    prefer_brush_colors: bool = False,
    default_color: tuple[int, int, int] = (188, 194, 204),
    max_faces: int = 45_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load GLB vertices (Z-up), faces, and uint8 sRGB vertex colors."""
    if prefer_brush_colors:
        try:
            gm = read_glb(glb_path, to_z_up=True)
            verts = np.asarray(gm.vertices, dtype=np.float64)
            faces = np.asarray(gm.faces, dtype=np.int32)
            colors_srgb = linear_to_srgb_u8(gm.colors)
            if len(faces) > max_faces:
                idx = np.linspace(0, len(faces) - 1, max_faces, dtype=np.int32)
                faces = faces[idx]
            return verts, faces, colors_srgb
        except Exception:
            pass

    mesh = trimesh.load(glb_path, force="mesh")
    verts = y_up_to_z_up(np.asarray(mesh.vertices, dtype=np.float64))
    faces = np.asarray(mesh.faces, dtype=np.int32)
    colors_srgb = np.tile(np.asarray(default_color, dtype=np.uint8), (len(verts), 1))
    try:
        vis = mesh.visual
        if hasattr(vis, "vertex_colors") and vis.vertex_colors is not None:
            vc = np.asarray(vis.vertex_colors)
            if vc.ndim == 2 and len(vc) == len(verts) and vc.shape[1] >= 3:
                if np.ptp(vc[:, :3]) > 0:
                    colors_srgb = vc[:, :3].astype(np.uint8)
    except Exception:
        pass

    if len(faces) > max_faces:
        idx = np.linspace(0, len(faces) - 1, max_faces, dtype=np.int32)
        faces = faces[idx]
    return verts, faces, colors_srgb


def render_pair_views(
    glb_path: Path,
    out_png: Path,
    *,
    prefer_brush_colors: bool = False,
    default_color: tuple[int, int, int] = (188, 194, 204),
    tile_size: int = 340,
    force: bool = False,
) -> Path:
    """Render a crisp 2-up horizontal strip (3/4 Iso + Opposite Iso) of a GLB."""
    if not force and out_png.is_file() and out_png.stat().st_mtime >= glb_path.stat().st_mtime:
        return out_png

    verts, faces, colors_srgb = _load_mesh_for_render(
        glb_path,
        prefer_brush_colors=prefer_brush_colors,
        default_color=default_color,
    )
    v_front = _rasterize_view(verts, faces, colors_srgb, azim_deg=40.0, elev_deg=26.0, size=tile_size)
    v_back = _rasterize_view(verts, faces, colors_srgb, azim_deg=220.0, elev_deg=24.0, size=tile_size)

    strip = Image.new("RGB", (tile_size * 2 + 1, tile_size), (242, 244, 247))
    strip.paste(v_front, (0, 0))
    strip.paste(v_back, (tile_size + 1, 0))

    draw = ImageDraw.Draw(strip)
    draw.line([(tile_size, 0), (tile_size, tile_size)], fill=(224, 224, 224), width=1)
    font = ImageFont.load_default()
    for x0, tag in ((10, "ISO 40°"), (tile_size + 11, "ISO 220°")):
        draw.rectangle([x0, 10, x0 + 64, 27], fill=(10, 10, 10))
        draw.text((x0 + 6, 13), tag, fill=(255, 255, 255), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    if out_png.suffix.lower() == ".webp":
        strip.save(out_png, format="WEBP", quality=88, method=6)
    else:
        strip.save(out_png, optimize=True)
    return out_png


def run_official_chamfer(completed_instances: list[str]) -> dict[str, Any]:
    """Run unmodified official 3DCodeBench shape_chamfer.py on completed instances."""
    cmd = [
        sys.executable,
        str(CHAMFER_SCRIPT),
        "--results-root",
        str(RESULTS_ROOT),
        "--data-root",
        str(DATA_ROOT),
        "--model",
        MODEL_SLUG,
        "--instances",
        *completed_instances,
    ]
    subprocess.run(cmd, check=True)
    metrics_path = RESULTS_ROOT / MODEL_SLUG / "_metrics" / "shape_chamfer.json"
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def build_html(
    *,
    slice_total: int,
    completed: list[dict[str, Any]],
    chamfer: dict[str, Any],
    out_html: Path,
    img_subdir: str = "views",
    img_ext: str = "webp",
) -> Path:
    """Write a Swiss-editorial minimalist HTML comparison report."""
    n_done = len(completed)
    n_valid = sum(1 for c in completed if c["valid"])
    mean_time = round(sum(float(c["elapsed_s"]) for c in completed) / n_done, 1) if n_done else 0.0
    cd_yaw_cond = chamfer["cd_yawmin"]["conditional_mean"]
    cd_yaw_pen = chamfer["cd_yawmin"]["penalized_mean"]
    cd_raw_cond = chamfer["cd"]["conditional_mean"]

    def _fmt(val: float | None, digits: int = 4) -> str:
        return f"{val:.{digits}f}" if isinstance(val, (int, float)) else "—"

    rows_html: list[str] = []
    for idx, item in enumerate(completed):
        inst = item["instance"]
        name_clean = inst.replace("_seed0", "")
        valid = bool(item["valid"])
        cd_yaw = item.get("cd_yawmin")
        cd_raw = item.get("cd")
        yaw_deg = item.get("yaw_argmin")
        status_cls = "badge-ok" if valid else "badge-fail"
        status_txt = "VALID GLB" if valid else (item.get("chamfer_status") or "FAILED")
        cd_sort = f"{cd_yaw:.6f}" if isinstance(cd_yaw, (int, float)) else "999999"

        ref_rel = f"{img_subdir}/{inst}_ref.{img_ext}"
        gen_rel = f"{img_subdir}/{inst}_gen.{img_ext}"
        if valid and item.get("has_gen_png"):
            gen_panel = (
                f'<img src="{html.escape(gen_rel)}" alt="{html.escape(name_clean)} generated mesh" '
                f'loading="lazy" onclick="openLightbox(this.src, \'{html.escape(name_clean)} — Generated (bonsai-2:27b)\')">'
            )
        else:
            err_msg = html.escape(item.get("error") or "No valid GLB output generated.")
            gen_panel = f'<div class="empty-mesh"><span>Generation failed</span><code>{err_msg}</code></div>'

        rows_html.append(
            f"""
            <article class="card" data-valid="{1 if valid else 0}" data-order="{idx}" data-cd="{cd_sort}" data-name="{html.escape(name_clean.lower())}">
              <div class="card-head">
                <div class="card-title-row">
                  <h2>{html.escape(name_clean)}</h2>
                  <span class="badge {status_cls}">{html.escape(status_txt)}</span>
                </div>
                <div class="meta-strip">
                  <span><b>CD yaw-min</b> {_fmt(cd_yaw)}</span>
                  <span><b>CD raw</b> {_fmt(cd_raw)}</span>
                  <span><b>Yaw</b> {f"{yaw_deg}°" if yaw_deg is not None else "—"}</span>
                  <span><b>Mesh</b> {item['vertices']:,} v / {item['faces']:,} f</span>
                  <span><b>Time</b> {item['elapsed_s']:.1f} s</span>
                </div>
              </div>
              <p class="prompt-text">{html.escape(item['prompt'])}</p>
              <div class="visual-grid">
                <div class="view-pane">
                  <div class="pane-label">Reference Ground Truth (YipengGao/3DCode)</div>
                  <img src="{html.escape(ref_rel)}" alt="{html.escape(name_clean)} reference" loading="lazy"
                       onclick="openLightbox(this.src, '{html.escape(name_clean)} — Reference Ground Truth')">
                </div>
                <div class="view-pane">
                  <div class="pane-label">Generated Output (brush-agent · bonsai-2:27b)</div>
                  {gen_panel}
                </div>
              </div>
            </article>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>3DCodeBench Official Evaluation — brush-agent</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --ink: #0A0A0A;
      --bg: #FFFFFF;
      --muted: #767676;
      --line: #E6E6E6;
      --surface: #F7F7F7;
      --accent: #9FE870;
      --accent-soft: #EDFBE2;
      --fail: #C93B3B;
      --fail-soft: #FDF1F1;
      --sans: 'Inter Tight', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      -webkit-font-smoothing: antialiased;
      line-height: 1.45;
    }}
    .wrap {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 40px 28px 80px;
    }}
    header {{
      border-bottom: 1px solid var(--ink);
      padding-bottom: 24px;
      margin-bottom: 28px;
    }}
    h1 {{
      margin: 0 0 10px;
      font-size: clamp(26px, 3vw, 36px);
      font-weight: 700;
      letter-spacing: -0.025em;
    }}
    .subtitle {{
      margin: 0;
      max-width: 820px;
      color: #3A3A3A;
      font-size: 16px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }}
    .kpi {{
      border: 1px solid var(--line);
      padding: 14px 16px;
      background: var(--bg);
    }}
    .kpi.highlight {{
      background: var(--accent-soft);
      border-color: var(--ink);
    }}
    .kpi-label {{
      font-family: var(--mono);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .kpi-val {{
      font-family: var(--mono);
      font-size: 22px;
      font-weight: 600;
      letter-spacing: -0.02em;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 0;
      border-top: 1px solid var(--line);
      border-bottom: 1px solid var(--line);
      margin-bottom: 28px;
    }}
    .btn-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    .ctrl-label {{
      font-family: var(--mono);
      font-size: 11px;
      text-transform: uppercase;
      color: var(--muted);
      margin-right: 4px;
    }}
    button {{
      font-family: var(--mono);
      font-size: 12px;
      background: var(--bg);
      color: var(--ink);
      border: 1px solid var(--line);
      padding: 6px 12px;
      cursor: pointer;
      transition: background 0.12s, border-color 0.12s;
    }}
    button:hover {{
      border-color: var(--ink);
    }}
    button.active {{
      background: var(--ink);
      color: var(--bg);
      border-color: var(--ink);
    }}
    .cards {{
      display: flex;
      flex-direction: column;
      gap: 28px;
    }}
    .card {{
      border: 1px solid var(--line);
      padding: 20px 22px 22px;
      background: var(--bg);
    }}
    .card-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--line);
      margin-bottom: 12px;
    }}
    .card-title-row {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    h2 {{
      margin: 0;
      font-size: 20px;
      font-weight: 600;
      letter-spacing: -0.015em;
    }}
    .badge {{
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border: 1px solid var(--ink);
    }}
    .badge-ok {{
      background: var(--accent-soft);
      color: var(--ink);
    }}
    .badge-fail {{
      background: var(--fail-soft);
      color: var(--fail);
      border-color: var(--fail);
    }}
    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      font-family: var(--mono);
      font-size: 12px;
      color: var(--muted);
    }}
    .meta-strip b {{
      color: var(--ink);
      font-weight: 500;
    }}
    .prompt-text {{
      margin: 0 0 16px;
      font-size: 14px;
      color: #2A2A2A;
      background: var(--surface);
      border-left: 2px solid var(--ink);
      padding: 10px 14px;
    }}
    .visual-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}
    @media (max-width: 820px) {{
      .visual-grid {{ grid-template-columns: 1fr; }}
    }}
    .view-pane {{
      border: 1px solid var(--line);
      background: var(--surface);
    }}
    .pane-label {{
      font-family: var(--mono);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      padding: 8px 12px;
      border-bottom: 1px solid var(--line);
      background: var(--bg);
    }}
    .view-pane img {{
      display: block;
      width: 100%;
      height: auto;
      cursor: zoom-in;
    }}
    .empty-mesh {{
      min-height: 220px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      align-items: center;
      padding: 20px;
      text-align: center;
      color: var(--fail);
      gap: 8px;
    }}
    .empty-mesh span {{
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
    }}
    .empty-mesh code {{
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
      max-width: 420px;
      word-break: break-word;
    }}
    .lightbox {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(10, 10, 10, 0.88);
      z-index: 1000;
      padding: 24px;
      align-items: center;
      justify-content: center;
      flex-direction: column;
      gap: 12px;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{
      max-width: 92vw;
      max-height: 82vh;
      background: #F2F4F7;
      border: 1px solid #FFFFFF;
    }}
    .lightbox-cap {{
      font-family: var(--mono);
      font-size: 12px;
      color: #FFFFFF;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>3DCodeBench Official Evaluation — brush-agent</h1>
      <p class="subtitle">
        Verbatim text-to-GLB benchmark on the 30-category stratified official slice of <code>YipengGao/3DCode</code>
        using <code>bonsai-2:27b</code> (lean native harness, <code>reasoning_effort=none</code>, <code>t=0.0</code>),
        scored directly with unmodified <code>metrics/shape_chamfer.py</code> (unit-sphere L2 Chamfer distance, 8,192 points; lower is better).
      </p>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Completed</div>
        <div class="kpi-val">{n_done} / {slice_total}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Valid GLBs</div>
        <div class="kpi-val">{n_valid} / {n_done} ({(100*n_valid/n_done) if n_done else 0:.0f}%)</div>
      </div>
      <div class="kpi highlight">
        <div class="kpi-label">CD yaw-min (cond)</div>
        <div class="kpi-val">{_fmt(cd_yaw_cond)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">CD yaw-min (penalized)</div>
        <div class="kpi-val">{_fmt(cd_yaw_pen)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Raw CD (cond)</div>
        <div class="kpi-val">{_fmt(cd_raw_cond)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Mean Time / Task</div>
        <div class="kpi-val">{mean_time:.1f} s</div>
      </div>
    </section>

    <div class="controls">
      <div class="btn-group">
        <span class="ctrl-label">Filter</span>
        <button class="active" data-filter="all" onclick="setFilter('all', this)">All ({n_done})</button>
        <button data-filter="valid" onclick="setFilter('valid', this)">Valid ({n_valid})</button>
        <button data-filter="fail" onclick="setFilter('fail', this)">Failed ({n_done - n_valid})</button>
      </div>
      <div class="btn-group">
        <span class="ctrl-label">Sort</span>
        <button class="active" onclick="sortCards('order', this)">Run Order</button>
        <button onclick="sortCards('best', this)">Best CD</button>
        <button onclick="sortCards('worst', this)">Worst CD</button>
        <button onclick="sortCards('alpha', this)">A–Z</button>
      </div>
    </div>

    <main class="cards" id="cards">
      {"".join(rows_html)}
    </main>
  </div>

  <div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
    <img id="lb-img" src="" alt="">
    <div class="lightbox-cap" id="lb-cap"></div>
  </div>

  <script>
    let currentFilter = 'all';
    function setFilter(kind, btn) {{
      currentFilter = kind;
      btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('.card').forEach(card => {{
        const v = card.dataset.valid === '1';
        const show = kind === 'all' || (kind === 'valid' && v) || (kind === 'fail' && !v);
        card.style.display = show ? '' : 'none';
      }});
    }}
    function sortCards(mode, btn) {{
      btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const wrap = document.getElementById('cards');
      const cards = Array.from(wrap.querySelectorAll('.card'));
      cards.sort((a, b) => {{
        if (mode === 'best') return parseFloat(a.dataset.cd) - parseFloat(b.dataset.cd);
        if (mode === 'worst') return parseFloat(b.dataset.cd) - parseFloat(a.dataset.cd);
        if (mode === 'alpha') return a.dataset.name.localeCompare(b.dataset.name);
        return parseInt(a.dataset.order, 10) - parseInt(b.dataset.order, 10);
      }});
      cards.forEach(c => wrap.appendChild(c));
    }}
    function openLightbox(src, cap) {{
      document.getElementById('lb-img').src = src;
      document.getElementById('lb-cap').textContent = cap;
      document.getElementById('lightbox').classList.add('open');
    }}
  </script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")
    return out_html


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 3DCodeBench comparison previews and HTML report.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for index.html and rendered views")
    parser.add_argument("--img-subdir", type=str, default="views", help="Subdirectory under --out-dir for rendered views")
    parser.add_argument("--img-format", choices=["webp", "png"], default="webp", help="Image format for rendered views")
    parser.add_argument("--skip-chamfer", action="store_true", help="Reuse existing shape_chamfer.json instead of re-running scorer")
    parser.add_argument("--force-render", action="store_true", help="Re-render cached images")
    args = parser.parse_args()

    t0 = time.perf_counter()
    slice_list = [str(x) for x in json.loads(SLICE_PATH.read_text(encoding="utf-8"))]
    model_dir = RESULTS_ROOT / MODEL_SLUG

    completed_meta: list[dict[str, Any]] = []
    for inst in slice_list:
        meta_file = model_dir / inst / "meta.json"
        if meta_file.is_file():
            completed_meta.append(json.loads(meta_file.read_text(encoding="utf-8")))

    if not completed_meta:
        raise SystemExit("No completed instances with meta.json found yet.")

    completed_names = [m["instance"] for m in completed_meta]
    metrics_path = model_dir / "_metrics" / "shape_chamfer.json"
    if args.skip_chamfer and metrics_path.is_file():
        chamfer = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        print(f"Scoring {len(completed_names)} completed instances with official shape_chamfer.py ...", flush=True)
        chamfer = run_official_chamfer(completed_names)
    by_inst = {row["instance"]: row for row in chamfer["per_instance"]}

    img_ext = args.img_format
    renders_dir = args.out_dir / args.img_subdir
    enriched: list[dict[str, Any]] = []
    for idx, meta in enumerate(completed_meta, 1):
        inst = meta["instance"]
        ref_glb = DATA_ROOT / inst / "glb" / f"{inst}.glb"
        gen_glb = model_dir / inst / "glb" / f"{inst}.glb"
        prompt = (DATA_ROOT / inst / "prompt_description.txt").read_text(encoding="utf-8").strip()

        ref_img = renders_dir / f"{inst}_ref.{img_ext}"
        render_pair_views(ref_glb, ref_img, prefer_brush_colors=False, force=args.force_render)

        has_gen_png = False
        if meta.get("valid") and gen_glb.is_file():
            gen_img = renders_dir / f"{inst}_gen.{img_ext}"
            render_pair_views(gen_glb, gen_img, prefer_brush_colors=True, force=args.force_render)
            has_gen_png = True

        ch = by_inst.get(inst, {})
        enriched.append(
            {
                **meta,
                "prompt": prompt,
                "cd": ch.get("cd"),
                "cd_yawmin": ch.get("cd_yawmin"),
                "yaw_argmin": ch.get("yaw_argmin"),
                "chamfer_status": ch.get("status"),
                "has_gen_png": has_gen_png,
            }
        )
        print(f"  [{idx:2d}/{len(completed_meta)}] rendered {inst} (cd_yawmin={ch.get('cd_yawmin')})", flush=True)

    out_html = build_html(
        slice_total=len(slice_list),
        completed=enriched,
        chamfer=chamfer,
        out_html=args.out_dir / "index.html",
        img_subdir=args.img_subdir,
        img_ext=img_ext,
    )
    print(f"Built {out_html} in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
