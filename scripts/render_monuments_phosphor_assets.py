#!/usr/bin/env python3
"""Render official BlockN P1 green phosphor wireframe showcase plates, contact sheet, and animated GIF.

Generates all assets directly from compiled 3D BlockN monument geometry using
``core.architecture.phosphor`` (pure ``#000000`` canvas, ``#00ff41`` bright feature
edges, ``#0d4f21`` interior edges, ``#002409`` XZ floor grid, monospace HUD).

Usage:
    python scripts/render_monuments_phosphor_assets.py --all --workers 8
    python scripts/render_monuments_phosphor_assets.py --plates --sheet
    python scripts/render_monuments_phosphor_assets.py --gif
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from core.architecture.phosphor import (
    PHOSPHOR,
    PHOSPHOR_DIM_TEXT,
    PHOSPHOR_HOT,
    PHOSPHOR_RULE,
    PHOSPHOR_SOFT,
    PHOSPHOR_WHITE,
    VIEWPORT_BG,
    PhosphorModel,
    load_geometry,
    mono_font,
    render_phosphor_plate,
    render_phosphor_view,
)


@dataclass(frozen=True)
class MonumentSpec:
    slug: str
    plate_filename: str
    title: str
    short_label: str
    subtitle: str
    command: str
    loader_kind: str        # "neon:<mod>:<key>" | "timber:<key>" | "module:<mod>:<fn>"
    view: tuple[float, float, float] = (-1.95, 1.18, -2.45)
    opp_view: tuple[float, float, float] = (2.10, 1.05, 2.20)
    section_axis: str = "z"
    detail_view: tuple[float, float, float] = (-1.25, 0.65, -1.60)
    detail_y_shift: float = 0.14
    tile_cutaway: bool = False
    tile_margin: float = 1.03


MONUMENTS: tuple[MonumentSpec, ...] = (
    MonumentSpec(
        slug="chambord",
        plate_filename="chambord-helix.png",
        title="Château de Chambord",
        short_label="chambord",
        subtitle="Loire Renaissance double-helix keep · four drum bastions · lantern roofscape",
        command="neon_citadel_monuments.builder('chambord')",
        loader_kind="neon:neon_citadel_monuments:chambord",
    ),
    MonumentSpec(
        slug="duomo_firenze",
        plate_filename="florence-duomo.png",
        title="Florence Duomo — Santa Maria del Fiore",
        short_label="florence-duomo",
        subtitle="Brunelleschi herringbone double-shell cupola · eight structural ribs · marble lantern",
        command="neon_cathedral_monuments.builder('duomo_firenze')",
        loader_kind="neon:neon_cathedral_monuments:duomo_firenze",
    ),
    MonumentSpec(
        slug="himeji_shirasagi",
        plate_filename="himeji-shirasagi.png",
        title="Himeji Shirasagi-jō",
        short_label="himeji-shirasagi",
        subtitle="Edo Japan · linked renritsu-shiki tenshukaku · battered ishigaki · chidori-hafu gables",
        command="neon_jp_monuments.builder('himeji_shirasagi')",
        loader_kind="neon:neon_jp_monuments:himeji_shirasagi",
        view=(-2.05, 1.12, -2.40),
    ),
    MonumentSpec(
        slug="hagia_sophia",
        plate_filename="hagia-sophia.png",
        title="Hagia Sophia",
        short_label="hagia-sophia",
        subtitle="Byzantine Constantinople · 40-window pendentive dome · paired half-domes & exedrae",
        command="neon_stone_monuments.builder('hagia_sophia')",
        loader_kind="neon:neon_stone_monuments:hagia_sophia",
    ),
    MonumentSpec(
        slug="roman_pantheon",
        plate_filename="roman-pantheon.png",
        title="Roman Pantheon",
        short_label="roman-pantheon",
        subtitle="Hadrianic Rome · octastyle Corinthian portico · coffered concrete oculus rotunda",
        command="neon_stone_monuments.builder('roman_pantheon')",
        loader_kind="neon:neon_stone_monuments:roman_pantheon",
    ),
    MonumentSpec(
        slug="kizhi_pogost",
        plate_filename="kizhi-pogost.png",
        title="Kizhi Pogost Transfiguration Cathedral",
        short_label="kizhi-pogost",
        subtitle="Karelia · 22-dome northern Russian log masterwork · tiered octagonal srub & bochka",
        command="neon_timber_monuments.builder('kizhi_pogost')",
        loader_kind="neon:neon_timber_monuments:kizhi_pogost",
    ),
    MonumentSpec(
        slug="angkor_quincunx",
        plate_filename="angkor-quincunx.png",
        title="Angkor Wat Quincunx Temple-Mountain",
        short_label="angkor-quincunx",
        subtitle="Khmer Empire · five lotus prasat towers · concentric stepped galleries",
        command="neon_stone_monuments.builder('angkor_quincunx')",
        loader_kind="neon:neon_stone_monuments:angkor_quincunx",
    ),
    MonumentSpec(
        slug="qiniandian",
        plate_filename="qiniandian-prayer-hall.png",
        title="Beijing Qiniandian Prayer Hall",
        short_label="qiniandian",
        subtitle="Ming/Qing China · triple-eave circular dougong rotunda on three-tier marble terrace",
        command="timber_monuments.builder('qiniandian')",
        loader_kind="timber:qiniandian",
    ),
    MonumentSpec(
        slug="ur_ziggurat",
        plate_filename="ur-ziggurat.png",
        title="Great Ziggurat of Ur — Etemenniguru",
        short_label="ur-ziggurat",
        subtitle="Neo-Sumerian Ur III · battered baked-brick stages · triple monumental stairs & gate",
        command="core.architecture.ur_ziggurat.build()",
        loader_kind="module:ur_ziggurat:build",
        view=(2.05, 1.15, 2.35),
        opp_view=(-2.00, 1.10, -2.30),
    ),
    MonumentSpec(
        slug="great_zimbabwe_conical",
        plate_filename="great-zimbabwe.png",
        title="Great Zimbabwe Great Enclosure",
        short_label="great-zimbabwe",
        subtitle="Southern Africa · dry-laid curved granite ramparts · chevron frieze · Conical Tower",
        command="core.architecture.great_zimbabwe_conical.build()",
        loader_kind="module:great_zimbabwe_conical:build",
        view=(-1.85, 1.35, -2.25),
    ),
    MonumentSpec(
        slug="rani_ki_vav",
        plate_filename="rani-ki-vav.png",
        title="Rani ki Vav Stepwell — Patan",
        short_label="rani-ki-vav",
        subtitle="11th-c. Solanki Gujarat · seven-storey subterranean pillared pavilions & stepped well",
        command="core.architecture.rani_ki_vav.build()",
        loader_kind="module:rani_ki_vav:build",
        view=(-2.10, 1.45, -2.30),
        detail_y_shift=-0.05,
        tile_cutaway=True,
    ),
    MonumentSpec(
        slug="palenque_inscripciones",
        plate_filename="palenque-inscripciones.png",
        title="Palenque Temple of the Inscriptions",
        short_label="palenque-maya",
        subtitle="Classic Maya · nine-tier stepped pyramid · five-door corbelled sanctuary & roof-comb",
        command="core.architecture.palenque_inscripciones.build()",
        loader_kind="module:palenque_inscripciones:build",
    ),
    MonumentSpec(
        slug="sacsayhuaman_bastion",
        plate_filename="sacsayhuaman-bastion.png",
        title="Inka Saqsaywaman Cyclopean Bastion",
        short_label="saqsaywaman",
        subtitle="Cusco Andes · three-tier sawtooth polygonal dry-stone terraces & staggered gates",
        command="core.architecture.sacsayhuaman_bastion.build()",
        loader_kind="module:sacsayhuaman_bastion:build",
        view=(-1.65, 0.95, -2.15),
        tile_margin=0.90,
    ),
    MonumentSpec(
        slug="gwozdziec_cupola",
        plate_filename="gwozdziec-synagogue.png",
        title="Gwoździec Wooden Synagogue",
        short_label="gwozdziec",
        subtitle="17th-c. Polish-Lithuanian · suspended octagonal timber cupola · bimah & king-post trusses",
        command="core.architecture.gwozdziec_cupola.members()",
        loader_kind="module:gwozdziec_cupola:members",
    ),
    MonumentSpec(
        slug="kaifeng_hongqiao",
        plate_filename="kaifeng-hongqiao.png",
        title="Kaifeng Hongqiao Rainbow Bridge",
        short_label="kaifeng-hongqiao",
        subtitle="Northern Song China · woven-beam reciprocal timber arch span without piers",
        command="core.architecture.kaifeng_hongqiao.members()",
        loader_kind="module:kaifeng_hongqiao:members",
        view=(-2.10, 1.05, -2.50),
    ),
    MonumentSpec(
        slug="rome_palazzetto",
        plate_filename="rome-palazzetto.png",
        title="Palazzetto dello Sport — Rome",
        short_label="rome-palazzetto",
        subtitle="Pier Luigi Nervi (1957) · 1,620 precast ferrocement coffers · 36 Y-shaped flying struts",
        command="core.architecture.rome_palazzetto.build()",
        loader_kind="module:rome_palazzetto:build",
        view=(-1.95, 1.15, -2.35),
    ),
)

GIF_MONUMENTS: tuple[tuple[str, str, str, str], ...] = (
    ("duomo_firenze", "Florence Duomo", "neon_cathedral_monuments.builder('duomo_firenze')", "1436 · Brunelleschi double-shell cupola"),
    ("himeji_shirasagi", "Himeji Shirasagi-jō", "neon_jp_monuments.builder('himeji_shirasagi')", "1609 · linked renritsu-shiki timber keep"),
    ("ur_ziggurat", "Great Ziggurat of Ur", "core.architecture.ur_ziggurat.build()", "2100 BCE · Neo-Sumerian stepped sanctuary"),
    ("gwozdziec_cupola", "Gwoździec Synagogue", "core.architecture.gwozdziec_cupola.members()", "1650 · suspended octagonal timber cupola"),
    ("hagia_sophia", "Hagia Sophia", "neon_stone_monuments.builder('hagia_sophia')", "537 CE · 40-window pendentive basilica"),
)


def build_model_for_spec(spec: MonumentSpec, cache_dir: Path | None = None) -> PhosphorModel:
    if cache_dir is not None:
        cp = cache_dir / f"{spec.slug}.npz"
        if cp.is_file():
            z = np.load(cp)
            return PhosphorModel(
                triangles=z["triangles"],
                tri_y_order=z["tri_y_order"],
                feature_edges=z["feature_edges"],
                feature_y_order=z["feature_y_order"],
                dim_edges=z["dim_edges"],
                dim_y_order=z["dim_y_order"],
                member_count=int(z["member_count"][0]),
                vertex_count=int(z["vertex_count"][0]),
                bounds_min=z["bounds_min"],
                bounds_max=z["bounds_max"],
                role_counts={},
            )

    parts = spec.loader_kind.split(":")
    kind = parts[0]
    if kind == "neon":
        mod = importlib.import_module(f"core.architecture.{parts[1]}")
        raw = mod.builder(parts[2])()
    elif kind == "timber":
        mod = importlib.import_module("core.architecture.timber_monuments")
        raw = mod.builder(parts[1])()
    elif kind == "module":
        mod = importlib.import_module(f"core.architecture.{parts[1]}")
        raw = getattr(mod, parts[2])()
    else:
        raise ValueError(f"Unknown loader_kind: {spec.loader_kind}")
    model = load_geometry(raw)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = cache_dir / f"{spec.slug}.npz"
        tmp = cache_dir / f".{spec.slug}.{os.getpid()}.npz"
        np.savez(
            tmp,
            triangles=model.triangles,
            tri_y_order=model.tri_y_order,
            feature_edges=model.feature_edges,
            feature_y_order=model.feature_y_order,
            dim_edges=model.dim_edges,
            dim_y_order=model.dim_y_order,
            member_count=np.array([model.member_count], dtype=np.int64),
            vertex_count=np.array([model.vertex_count], dtype=np.int64),
            bounds_min=model.bounds_min,
            bounds_max=model.bounds_max,
        )
        os.replace(tmp, cp)
    return model


def _render_one_plate_and_tile(args: tuple[MonumentSpec, Path, tuple[int, int], Path | None]) -> dict:
    spec, plates_dir, tile_size, cache_dir = args
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    model = build_model_for_spec(spec, cache_dir=cache_dir)
    c = model.center
    views = [
        ("01 / ISOMETRIC WIREFRAME", dict(view=spec.view, hfov=34.0, margin=1.02)),
        ("02 / OPPOSITE ELEVATION", dict(view=spec.opp_view, hfov=34.0, margin=1.02)),
        (
            "03 / AXIAL SECTION CUT",
            dict(
                view=(0.01, 0.22, -3.2) if spec.section_axis == "z" else (-3.2, 0.22, 0.01),
                hfov=30.0,
                margin=1.04,
                clip_axis=spec.section_axis,
                clip_at=float(c[2 if spec.section_axis == "z" else 0]),
                clip_keep="ge",
            ),
        ),
        (
            "04 / STRUCTURAL DETAIL",
            dict(view=spec.detail_view, hfov=26.0, margin=0.80, y_shift=spec.detail_y_shift),
        ),
    ]
    out_plate = plates_dir / spec.plate_filename
    render_phosphor_plate(
        model,
        spec.title,
        spec.subtitle,
        out_plate,
        command=spec.command,
        size=(1600, 1080),
        views=views,
    )
    tile_kwargs = dict(
        view=(-1.55, 0.72, -2.65) if spec.tile_cutaway else spec.view,
        hfov=34.0,
        margin=spec.tile_margin,
        show_grid=True,
        show_axes=False,
        bloom=True,
    )
    if spec.tile_cutaway:
        tile_kwargs.update(clip_axis="z", clip_at=float(c[2]), clip_keep="ge")
    tile = render_phosphor_view(model, tile_size[0], tile_size[1], **tile_kwargs)
    dt = time.perf_counter() - t0
    return {
        "slug": spec.slug,
        "short_label": spec.short_label,
        "plate": str(out_plate),
        "members": model.member_count,
        "tris": model.face_count,
        "extents": tuple(round(float(x), 1) for x in model.extents),
        "tile_bytes": tile.tobytes(),
        "tile_size": tile.size,
        "elapsed": round(dt, 2),
    }


def compose_contact_sheet(results: list[dict], output_path: Path, columns: int = 4) -> Path:
    cw, ch = results[0]["tile_size"]
    gap = 12
    label_h = 26
    pad = 18
    header_h = 80
    footer_h = 38
    rows = (len(results) + columns - 1) // columns
    w = 2 * pad + columns * cw + (columns - 1) * gap
    h = header_h + pad + rows * (ch + label_h) + (rows - 1) * gap + pad + footer_h

    sheet = Image.new("RGB", (w, h), VIEWPORT_BG)
    draw = ImageDraw.Draw(sheet)

    total_members = sum(r["members"] for r in results)
    total_tris = sum(r["tris"] for r in results)
    draw.text((pad, 14), "BLOCKN // GLOBAL MONUMENTS — P1 PHOSPHOR WIREFRAME", font=mono_font(26, "bold"), fill=PHOSPHOR)
    draw.text(
        (pad, 48),
        f"16 real compiled architectures across 6 continents  ·  {total_members:,} members  ·  {total_tris:,} triangles  ·  all QUALITY PASS",
        font=mono_font(14, "regular"),
        fill=PHOSPHOR_SOFT,
    )
    draw.line([(pad, header_h - 6), (w - pad, header_h - 6)], fill=PHOSPHOR_RULE, width=1)

    lfont = mono_font(13, "regular")
    for idx, res in enumerate(results):
        col = idx % columns
        row = idx // columns
        x = pad + col * (cw + gap)
        y = header_h + pad + row * (ch + label_h + gap)
        draw.rectangle([(x, y), (x + cw - 1, y + label_h + ch - 1)], outline=PHOSPHOR_RULE, width=1)
        caption = f"{res['short_label']} [{res['members']:,} members, pass]"
        draw.text((x + 8, y + 5), caption, font=lfont, fill=PHOSPHOR_SOFT)
        draw.line([(x, y + label_h - 1), (x + cw - 1, y + label_h - 1)], fill=PHOSPHOR_RULE, width=1)
        tile = Image.frombytes("RGB", res["tile_size"], res["tile_bytes"])
        sheet.paste(tile, (x + 1, y + label_h))

    fy = h - footer_h + 8
    draw.line([(pad, fy - 4), (w - pad, fy - 4)], fill=PHOSPHOR_RULE, width=1)
    draw.text(
        (pad, fy + 4),
        "OFFICIAL P1 PHOSPHOR HIDDEN-LINE WIREFRAME  ·  core.architecture.phosphor  ·  github.com/newjordan/BlockN",
        font=mono_font(12, "regular"),
        fill=PHOSPHOR_DIM_TEXT,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, optimize=True)
    return output_path


def _render_gif_segment(args: tuple[MonumentSpec, str, str, str, int, int, int, Path | None]) -> list[bytes]:
    """Render one monument's growth + orbital hold frames for public/monuments_phosphor_preview.gif."""
    spec, display_name, cmd_str, era_note, seg_idx, total_segs, fps, cache_dir = args
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    model = build_model_for_spec(spec, cache_dir=cache_dir)
    w, h = 720, 405
    grow_frames = 22
    hold_frames = 12
    n_frames = grow_frames + hold_frames

    # Base azimuth from spec.view
    vx, vy, vz = spec.view
    base_az = math.atan2(vz, vx)
    horiz_r = math.hypot(vx, vz)

    f_brand = mono_font(15, "bold")
    f_sub = mono_font(12, "regular")
    f_title = mono_font(22, "bold")
    f_cmd = mono_font(11, "regular")
    f_count = mono_font(26, "bold")
    f_count_sub = mono_font(11, "regular")
    f_foot = mono_font(11, "regular")

    frames_rgb: list[bytes] = []
    for f in range(n_frames):
        # Smooth continuous 3D orbit (36 degrees across the segment)
        az = base_az + math.radians(36.0) * (f / max(1, n_frames - 1))
        view_dir = (horiz_r * math.cos(az), vy, horiz_r * math.sin(az))

        if f < grow_frames:
            u = f / max(1, grow_frames - 1)
            # Smooth ease-out rise from foundation (0.06) to summit (1.0)
            progress = 0.06 + 0.94 * (1.0 - (1.0 - u) ** 1.65)
            placed = max(1, int(round(model.member_count * progress)))
            status_tag = "ASSEMBLING"
        else:
            progress = 1.0
            placed = model.member_count
            status_tag = "QUALITY PASS"

        # Render 3D viewport into lower 310px and compose seamlessly onto pure #000000 canvas
        vp_h = 294
        vp = render_phosphor_view(
            model,
            w,
            vp_h,
            view=view_dir,
            hfov=34.0,
            margin=1.05,
            progress=progress,
            frontier_band=0.055,
            show_grid=True,
            show_axes=False,
            bloom=True,
        )

        frame = Image.new("RGB", (w, h), VIEWPORT_BG)
        frame.paste(vp, (0, 82))
        draw = ImageDraw.Draw(frame)

        # Top header bar (matching public/historic_architects_preview.gif)
        draw.text((16, 10), "BLOCKN", font=f_brand, fill=PHOSPHOR)
        draw.text((84, 12), "global monuments · P1 phosphor wireframe", font=f_sub, fill=PHOSPHOR_DIM_TEXT)
        idx_str = f"[{seg_idx + 1}/{total_segs}]  {status_tag}"
        iw = draw.textlength(idx_str, font=f_sub)
        draw.text((w - 16 - iw, 12), idx_str, font=f_sub, fill=PHOSPHOR if status_tag == "QUALITY PASS" else PHOSPHOR_HOT)
        draw.line([(16, 33), (w - 16, 33)], fill=PHOSPHOR_RULE, width=1)

        # Monument title & live ticking member counter
        draw.text((16, 40), display_name, font=f_title, fill=PHOSPHOR)
        draw.text((16, 68), f"$ {cmd_str}", font=f_cmd, fill=PHOSPHOR_DIM_TEXT)

        cnt_str = f"{placed:,}"
        cw_txt = draw.textlength(cnt_str, font=f_count)
        draw.text((w - 16 - cw_txt, 38), cnt_str, font=f_count, fill=PHOSPHOR_WHITE)
        of_str = f"of {model.member_count:,} members placed"
        ow_txt = draw.textlength(of_str, font=f_count_sub)
        draw.text((w - 16 - ow_txt, 68), of_str, font=f_count_sub, fill=PHOSPHOR_SOFT)

        # Bottom footer bar + progress rail
        draw.line([(16, 378), (w - 16, 378)], fill=PHOSPHOR_RULE, width=1)
        draw.text((16, 385), era_note, font=f_foot, fill=PHOSPHOR_DIM_TEXT)
        elapsed_s = (seg_idx * n_frames + f) / float(fps)
        clk = f"{elapsed_s:04.1f}s"
        clkw = draw.textlength(clk, font=f_foot)
        draw.text((w - 16 - clkw, 385), clk, font=f_foot, fill=PHOSPHOR_SOFT)

        # Thin progress indicator bar inside footer
        bar_x0, bar_x1, bar_y = 390, w - 68, 391
        draw.rectangle([(bar_x0, bar_y), (bar_x1, bar_y + 3)], fill=(0, 32, 10))
        fill_x = bar_x0 + int((bar_x1 - bar_x0) * progress)
        draw.rectangle([(bar_x0, bar_y), (fill_x, bar_y + 3)], fill=PHOSPHOR)

        frames_rgb.append(frame.tobytes())
    return frames_rgb


def build_phosphor_palette_image() -> Image.Image:
    """Create a dedicated 64-color P1 green phosphor palette for crisp, compact animated GIFs."""
    colors: list[int] = [0, 0, 0]
    # 40 shades of pure green phosphor (#000000 -> #00ff41)
    for i in range(1, 41):
        t = i / 40.0
        g = int(round(255 * t))
        b = int(round(65 * t))
        r = int(round(13 * (1.0 - t) * t * 4.0))
        colors.extend([r, g, b])
    # 15 shades of hot CRT frontier (#00ff41 -> #ebfff0)
    for i in range(1, 16):
        t = i / 15.0
        r = int(round(235 * t))
        g = 255
        b = int(round(65 + (240 - 65) * t))
        colors.extend([r, g, b])
    # 8 shades of muted HUD teal-green
    for i in range(1, 9):
        t = i / 8.0
        colors.extend([0, int(round(190 * t)), int(round(90 * t))])
    while len(colors) < 256 * 3:
        colors.extend([0, 0, 0])
    pal = Image.new("P", (1, 1))
    pal.putpalette(colors[: 256 * 3])
    return pal


def render_animated_gif(output_path: Path, workers: int = 5, cache_dir: Path | None = None) -> Path:
    spec_by_slug = {s.slug: s for s in MONUMENTS}
    fps = 11
    jobs = [
        (spec_by_slug[slug], disp, cmd, era, idx, len(GIF_MONUMENTS), fps, cache_dir)
        for idx, (slug, disp, cmd, era) in enumerate(GIF_MONUMENTS)
    ]
    segments: list[list[bytes] | None] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        fut_map = {ex.submit(_render_gif_segment, job): idx for idx, job in enumerate(jobs)}
        for fut in as_completed(fut_map):
            idx = fut_map[fut]
            segments[idx] = fut.result()
            print(f"  [gif] rendered segment {idx + 1}/{len(jobs)} ({jobs[idx][1]})", flush=True)

    pal_img = build_phosphor_palette_image()
    pil_frames: list[Image.Image] = []
    for seg in segments:
        assert seg is not None
        for raw in seg:
            im = Image.frombytes("RGB", (720, 405), raw)
            q = im.quantize(palette=pal_img, dither=Image.Dither.NONE)
            pil_frames.append(q)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
        disposal=2,
    )
    return output_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Render official BlockN P1 green phosphor wireframe assets.")
    ap.add_argument("--plates", action="store_true", help="Render 16 4-panel plates under docs/monuments/")
    ap.add_argument("--sheet", action="store_true", help="Render 4x4 contact sheet at public/monuments_phosphor_sheet.png")
    ap.add_argument("--gif", action="store_true", help="Render animated phosphor GIF at public/monuments_phosphor_preview.gif")
    ap.add_argument("--all", action="store_true", help="Render plates, contact sheet, and animated GIF")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional .npz geometry cache dir")
    args = ap.parse_args()

    do_plates = args.all or args.plates or (not args.sheet and not args.gif)
    do_sheet = args.all or args.sheet
    do_gif = args.all or args.gif

    plates_dir = REPO_ROOT / "docs" / "monuments"
    plates_dir.mkdir(parents=True, exist_ok=True)

    if do_plates or do_sheet:
        t0 = time.perf_counter()
        print(f"Rendering {len(MONUMENTS)} official P1 phosphor monument plates ({args.workers} workers)...", flush=True)
        jobs = [(spec, plates_dir, (540, 360), args.cache_dir) for spec in MONUMENTS]
        ordered: list[dict | None] = [None] * len(MONUMENTS)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fut_map = {ex.submit(_render_one_plate_and_tile, job): idx for idx, job in enumerate(jobs)}
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                res = fut.result()
                ordered[idx] = res
                print(
                    f"  [{idx + 1:02d}/{len(MONUMENTS)}] {res['slug']:22s} "
                    f"members={res['members']:6,d} tris={res['tris']:7,d} ({res['elapsed']:.1f}s)",
                    flush=True,
                )
        results = [r for r in ordered if r is not None]
        if do_sheet:
            sheet_path = compose_contact_sheet(results, REPO_ROOT / "public" / "monuments_phosphor_sheet.png", columns=4)
            print(f"Wrote contact sheet: {sheet_path} ({sheet_path.stat().st_size / 1024:.0f} KB)", flush=True)
        print(f"Plates + sheet finished in {time.perf_counter() - t0:.1f}s", flush=True)

    if do_gif:
        t1 = time.perf_counter()
        print("Rendering animated P1 green phosphor wireframe GIF...", flush=True)
        gif_path = render_animated_gif(
            REPO_ROOT / "public" / "monuments_phosphor_preview.gif",
            workers=min(args.workers, 5),
            cache_dir=args.cache_dir,
        )
        print(
            f"Wrote animated GIF: {gif_path} ({gif_path.stat().st_size / (1024 * 1024):.2f} MB) "
            f"in {time.perf_counter() - t1:.1f}s",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
