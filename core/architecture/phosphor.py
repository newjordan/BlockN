"""Official BlockN pure-Python P1 green phosphor hidden-line wireframe renderer.

Matches the desktop workbench palette (`gui/viewport.py`, `gui/theme.py`, and
`scripts/render_two_architects_demo.py`) without requiring an X11/Wayland
display, OpenGL context, PyVista, or PyQt5:

- Canvas / hidden-line face fill: ``#000000``
- Bright P1 phosphor feature traces: ``#00ff41``
- Interior tessellation traces: ``#0d4f21``
- Floor reference grid: ``#002409``
- Technical HUD rules & frames: ``#00461e`` / ``#008822``
- Active placement frontier / hot CRT glow: ``#b9ffc8`` / ``#7dff7d``
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import trimesh

from core.architecture.projection import perspective

# Canonical P1 green CRT phosphor palette (mirrors gui/viewport.py & gui/theme.py)
VIEWPORT_BG = (0, 0, 0)
PHOSPHOR = (0, 255, 65)            # #00ff41 bright feature-edge traces
PHOSPHOR_SOFT = (0, 190, 90)       # #00be5a secondary telemetry text
PHOSPHOR_DIM_TEXT = (0, 150, 70)   # #009646 muted annotations
PHOSPHOR_DIM = (13, 79, 33)        # #0d4f21 dim interior tessellation edges
PHOSPHOR_MID = (0, 128, 36)        # #008024 mid-tone structural ribs
PHOSPHOR_RULE = (0, 70, 30)        # #00461e 1px rules & card borders
PHOSPHOR_GRID = (0, 36, 9)         # #002409 quiet XZ floor grid
PHOSPHOR_HUD_BG = (0, 14, 4)       # #000e04 dark HUD badge fill
PHOSPHOR_HOT = (205, 255, 215)     # #cdffd7 active placement frontier highlight
PHOSPHOR_WHITE = (235, 255, 240)   # #ebfff0 numeric counter highlight

FEATURE_EDGE_ANGLE_DEG = 24.0
DEFAULT_VIEW = (-1.95, 1.18, -2.45)

_FONT_DIRS = (
    "/usr/share/fonts/TTF",
    "/usr/share/fonts/truetype/jetbrains-mono",
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/truetype/noto",
    "/usr/share/fonts/noto",
    "/usr/share/fonts/liberation",
    "/usr/local/share/fonts",
    "~/.local/share/fonts",
)
_FONT_NAMES = {
    "regular": (
        "JetBrainsMono-Medium.ttf",
        "JetBrainsMono-Regular.ttf",
        "BerkeleyMono-Regular.ttf",
        "DejaVuSansMono.ttf",
        "NotoSansMono-Regular.ttf",
        "LiberationMono-Regular.ttf",
    ),
    "bold": (
        "JetBrainsMono-ExtraBold.ttf",
        "JetBrainsMono-Bold.ttf",
        "BerkeleyMono-Bold.ttf",
        "DejaVuSansMono-Bold.ttf",
        "NotoSansMono-Bold.ttf",
        "LiberationMono-Bold.ttf",
    ),
}
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def mono_font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load an installed monospace font matching BlockN's CRT technical HUD."""
    key = (weight, int(size))
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    names = _FONT_NAMES.get(weight, _FONT_NAMES["regular"])
    for name in names:
        for folder in _FONT_DIRS:
            cand = Path(folder).expanduser() / name
            if cand.is_file():
                font = ImageFont.truetype(str(cand), int(size))
                _FONT_CACHE[key] = font
                return font
    # Fallback to repo-local DejaVuSansMono if present
    repo_font = Path(__file__).resolve().parents[2] / "public/historic/DejaVuSansMono.ttf"
    if repo_font.is_file():
        font = ImageFont.truetype(str(repo_font), int(size))
        _FONT_CACHE[key] = font
        return font
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


@dataclass
class PhosphorModel:
    """Prepared geometry and extracted two-tier phosphor edges for hidden-line rendering."""

    triangles: np.ndarray          # (T, 3, 3) float32 world triangles (Y-up)
    tri_y_order: np.ndarray        # (T,) float32 triangle min-Y for vertical growth
    feature_edges: np.ndarray      # (F, 2, 3) float32 sharp / boundary / member edges
    feature_y_order: np.ndarray    # (F,) float32 edge mid-Y for growth frontier
    dim_edges: np.ndarray          # (D, 2, 3) float32 coplanar interior tessellation edges
    dim_y_order: np.ndarray        # (D,) float32 edge mid-Y
    member_count: int
    vertex_count: int
    bounds_min: np.ndarray         # (3,) float64
    bounds_max: np.ndarray         # (3,) float64
    role_counts: dict[str, int]

    @property
    def face_count(self) -> int:
        return int(len(self.triangles))

    @property
    def extents(self) -> np.ndarray:
        return self.bounds_max - self.bounds_min

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.bounds_min + self.bounds_max)


def _extract_edges_batched(
    all_verts: np.ndarray,
    all_faces: np.ndarray,
    vert_mesh_ids: np.ndarray,
    cos_thresh: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass vectorized feature & interior edge extraction across tens of thousands of members.

    Welds coincident vertices strictly *within* each member (`vert_mesh_ids`) so flat-shaded
    GLB/trimesh boxes share clean corner edges while preserving distinct seams between adjacent blocks.
    """
    if len(all_faces) == 0 or len(all_verts) == 0:
        empty = np.zeros((0, 2, 3), dtype=np.float32)
        return empty, empty

    v = np.asarray(all_verts, dtype=np.float64)
    f = np.asarray(all_faces, dtype=np.int64)
    tris = v[f]  # (F, 3, 3)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    if not valid.any():
        empty = np.zeros((0, 2, 3), dtype=np.float32)
        return empty, empty
    f = f[valid]
    normals = cross[valid] / norms[valid]

    # Single-pass weld of (mesh_id, qx, qy, qz) via 16-byte structured keys
    q = np.round(v * 4000.0).astype(np.int32)
    keys_4 = np.empty((len(v), 4), dtype=np.int32)
    keys_4[:, 0] = vert_mesh_ids.astype(np.int32)
    keys_4[:, 1:] = q
    keys_view = np.ascontiguousarray(keys_4).view(np.dtype((np.void, 16))).ravel()
    _, inv = np.unique(keys_view, return_inverse=True)
    qf = inv[f]  # (F, 3)

    e0 = qf[:, [0, 1]]
    e1 = qf[:, [1, 2]]
    e2 = qf[:, [2, 0]]
    all_qedges = np.vstack((e0, e1, e2))
    raw_edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    face_ids = np.tile(np.arange(len(f), dtype=np.int64), 3)

    lo = np.minimum(all_qedges[:, 0], all_qedges[:, 1])
    hi = np.maximum(all_qedges[:, 0], all_qedges[:, 1])
    non_deg = lo != hi
    lo = lo[non_deg]
    hi = hi[non_deg]
    raw_edges = raw_edges[non_deg]
    face_ids = face_ids[non_deg]

    if len(lo) == 0:
        empty = np.zeros((0, 2, 3), dtype=np.float32)
        return empty, empty

    # Pack undirected edge keys (lo, hi) into 16-byte void view (safe for arbitrary vertex counts)
    ekeys = np.empty((len(lo), 2), dtype=np.int64)
    ekeys[:, 0] = lo
    ekeys[:, 1] = hi
    eview = np.ascontiguousarray(ekeys).view(np.dtype((np.void, 16))).ravel()
    order = np.argsort(eview, kind="mergesort")
    eview_s = eview[order]
    raw_s = raw_edges[order]
    fids_s = face_ids[order]

    change = np.empty(len(eview_s) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = eview_s[1:] != eview_s[:-1]
    starts = np.flatnonzero(change[:-1])
    counts = np.diff(np.flatnonzero(change))

    bnd_mask = counts != 2
    pair_mask = counts == 2

    feat_idx_parts = [starts[bnd_mask]]
    dim_idx_parts = []

    if pair_mask.any():
        p_starts = starts[pair_mask]
        n0 = normals[fids_s[p_starts]]
        n1 = normals[fids_s[p_starts + 1]]
        dots = np.einsum("ij,ij->i", n0, n1)
        sharp = dots < cos_thresh
        feat_idx_parts.append(p_starts[sharp])
        dim_idx_parts.append(p_starts[~sharp])

    feat_indices = np.concatenate(feat_idx_parts) if feat_idx_parts else np.zeros(0, dtype=np.int64)
    dim_indices = np.concatenate(dim_idx_parts) if dim_idx_parts else np.zeros(0, dtype=np.int64)

    feat_edges = v[raw_s[feat_indices]].astype(np.float32) if len(feat_indices) else np.zeros((0, 2, 3), dtype=np.float32)
    dim_edges = v[raw_s[dim_indices]].astype(np.float32) if len(dim_indices) else np.zeros((0, 2, 3), dtype=np.float32)
    return feat_edges, dim_edges


def _iter_meshes(source) -> list[tuple[str, trimesh.Trimesh]]:
    """Normalize any BlockN build output, GLB path, scene, or member list into (role, Trimesh) pairs."""
    if isinstance(source, (str, Path)):
        loaded = trimesh.load(str(source), force="scene")
        return _iter_meshes(loaded)

    if isinstance(source, trimesh.Trimesh):
        return [("mesh", source)]

    if isinstance(source, trimesh.Scene):
        out: list[tuple[str, trimesh.Trimesh]] = []
        for node_name in source.graph.nodes_geometry:
            mat, geom_name = source.graph[node_name]
            geom = source.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                m = geom.copy()
                if mat is not None and not np.allclose(mat, np.eye(4)):
                    m.apply_transform(mat)
                out.append((str(geom_name), m))
        if not out:
            for gname, geom in source.geometry.items():
                if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                    out.append((str(gname), geom))
        return out

    # BlockN BuildResult (has .scene.blocks)
    if hasattr(source, "scene") and hasattr(source.scene, "blocks"):
        out = []
        for blk in source.scene.blocks:
            mesh = getattr(blk, "mesh", None)
            if mesh is not None and len(getattr(mesh, "faces", ())) > 0:
                role = str(getattr(blk, "parameters", {}).get("component_role", getattr(blk, "block_type", "member")))
                out.append((role, mesh))
        return out

    # BlockN Scene (has .blocks)
    if hasattr(source, "blocks"):
        out = []
        for blk in source.blocks:
            mesh = getattr(blk, "mesh", None)
            if mesh is not None and len(getattr(mesh, "faces", ())) > 0:
                role = str(getattr(blk, "parameters", {}).get("component_role", getattr(blk, "block_type", "member")))
                out.append((role, mesh))
        return out

    # Sequence of (role, Trimesh) or Trimesh
    if isinstance(source, Iterable):
        out = []
        for item in source:
            if isinstance(item, trimesh.Trimesh):
                if len(item.faces) > 0:
                    out.append(("member", item))
            elif isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], trimesh.Trimesh):
                if len(item[1].faces) > 0:
                    out.append((str(item[0]), item[1]))
            elif isinstance(item, tuple) and len(item) >= 2 and isinstance(item[0], trimesh.Trimesh):
                if len(item[0].faces) > 0:
                    out.append((str(item[1]), item[0]))
        return out

    raise TypeError(f"Unsupported geometry source for phosphor renderer: {type(source)!r}")


def load_geometry(
    source,
    *,
    feature_angle_deg: float = FEATURE_EDGE_ANGLE_DEG,
    z_up_to_y_up: bool = False,
) -> PhosphorModel:
    """Compile any BlockN monument or GLB into a hidden-line P1 phosphor render model."""
    if isinstance(source, PhosphorModel):
        return source

    meshes = _iter_meshes(source)
    if not meshes:
        raise ValueError("No valid triangle geometry found in source")

    cos_thresh = math.cos(math.radians(feature_angle_deg))
    vert_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    mid_parts: list[np.ndarray] = []
    role_counts: dict[str, int] = {}
    v_offset = 0

    for mesh_idx, (role, mesh) in enumerate(meshes):
        role_counts[role] = role_counts.get(role, 0) + 1
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if z_up_to_y_up:
            verts = verts[:, [0, 2, 1]].copy()
            verts[:, 2] = -verts[:, 2]
        n_v = len(verts)
        vert_parts.append(verts)
        face_parts.append(faces + v_offset)
        mid_parts.append(np.full(n_v, mesh_idx, dtype=np.int32))
        v_offset += n_v

    all_verts = np.concatenate(vert_parts, axis=0)
    all_faces = np.concatenate(face_parts, axis=0)
    vert_mesh_ids = np.concatenate(mid_parts, axis=0)
    triangles = all_verts[all_faces].astype(np.float32)
    feature_edges, dim_edges = _extract_edges_batched(all_verts, all_faces, vert_mesh_ids, cos_thresh)
    total_verts = int(len(all_verts))

    pts = triangles.reshape(-1, 3)
    bmin = pts.min(axis=0).astype(np.float64)
    bmax = pts.max(axis=0).astype(np.float64)

    tri_y = triangles[:, :, 1].mean(axis=1).astype(np.float32)
    feat_y = feature_edges[:, :, 1].mean(axis=1).astype(np.float32) if len(feature_edges) else np.zeros(0, dtype=np.float32)
    dim_y = dim_edges[:, :, 1].mean(axis=1).astype(np.float32) if len(dim_edges) else np.zeros(0, dtype=np.float32)

    return PhosphorModel(
        triangles=triangles,
        tri_y_order=tri_y,
        feature_edges=feature_edges,
        feature_y_order=feat_y,
        dim_edges=dim_edges,
        dim_y_order=dim_y,
        member_count=len(meshes),
        vertex_count=total_verts,
        bounds_min=bmin,
        bounds_max=bmax,
        role_counts=role_counts,
    )


def _camera_basis(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])):
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return right, down, forward


def frame_camera(
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    direction: Sequence[float] = DEFAULT_VIEW,
    *,
    width: int,
    height: int,
    hfov: float = 34.0,
    margin: float = 1.15,
    y_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute an architectural camera eye & target framing the full 3D bounding box."""
    center = 0.5 * (bounds_min + bounds_max)
    corners = np.array(
        [
            [x, y, z]
            for x in (bounds_min[0], bounds_max[0])
            for y in (bounds_min[1], bounds_max[1])
            for z in (bounds_min[2], bounds_max[2])
        ],
        dtype=np.float64,
    )
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    # Direction points from target toward eye (same convention as gui/camera.py)
    temp_eye = center + d * 10.0
    right, down, forward = _camera_basis(temp_eye, center)
    rel = corners - center
    rx = np.abs(rel @ right).max()
    ry = np.abs(rel @ down).max()
    rz = np.abs(rel @ forward).max()

    tan_h = math.tan(math.radians(hfov * 0.5))
    tan_v = tan_h * (height / max(1.0, float(width)))
    dist_x = (rx * margin) / max(tan_h, 1e-6)
    dist_y = (ry * margin) / max(tan_v, 1e-6)
    dist = max(dist_x, dist_y) + rz * 0.55
    target = center.copy()
    if y_shift != 0.0:
        target[1] += (bounds_max[1] - bounds_min[1]) * y_shift
    eye = target + d * max(dist, 1.0)
    return eye, target


def _min_depth_3x3(depth: np.ndarray) -> np.ndarray:
    """Fast 3x3 neighborhood minimum depth for crisp anti-Z-fighting edge visibility."""
    h, w = depth.shape
    padded = np.pad(depth, 1, mode="edge")
    out = depth.copy()
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            np.minimum(out, padded[dy : dy + h, dx : dx + w], out=out)
    return out


def _draw_z_segments(
    canvas: np.ndarray,
    z_near: np.ndarray,
    segments: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    down: np.ndarray,
    forward: np.ndarray,
    focal: float,
    color: tuple[int, int, int],
    *,
    near: float = 0.05,
    depth_bias: float = 0.012,
    thick: bool = False,
    blend_max: bool = True,
) -> None:
    """Vectorized perspective-correct Z-buffered 3D line rasterizer onto RGB uint8 canvas."""
    if len(segments) == 0:
        return
    h, w, _ = canvas.shape
    basis = np.column_stack((right, down, forward))  # (3, 3)

    p0 = (segments[:, 0].astype(np.float64) - eye) @ basis  # (M, 3) -> x, y, z_fwd
    p1 = (segments[:, 1].astype(np.float64) - eye) @ basis

    # Clip against near plane
    in0 = p0[:, 2] >= near
    in1 = p1[:, 2] >= near
    keep = in0 | in1
    if not keep.any():
        return
    p0 = p0[keep]
    p1 = p1[keep]
    in0 = in0[keep]
    in1 = in1[keep]

    clip0 = (~in0) & in1
    if clip0.any():
        t = (near - p0[clip0, 2]) / (p1[clip0, 2] - p0[clip0, 2])
        p0[clip0] = p0[clip0] + (p1[clip0] - p0[clip0]) * t[:, None]
        p0[clip0, 2] = near

    clip1 = in0 & (~in1)
    if clip1.any():
        t = (near - p1[clip1, 2]) / (p0[clip1, 2] - p1[clip1, 2])
        p1[clip1] = p1[clip1] + (p0[clip1] - p1[clip1]) * t[:, None]
        p1[clip1, 2] = near

    invz0 = 1.0 / p0[:, 2]
    invz1 = 1.0 / p1[:, 2]
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    sx0 = p0[:, 0] * focal * invz0 + cx
    sy0 = p0[:, 1] * focal * invz0 + cy
    sx1 = p1[:, 0] * focal * invz1 + cx
    sy1 = p1[:, 1] * focal * invz1 + cy

    # Frustum cull off-screen segments
    on_screen = (
        (np.maximum(sx0, sx1) >= -2)
        & (np.minimum(sx0, sx1) <= w + 1)
        & (np.maximum(sy0, sy1) >= -2)
        & (np.minimum(sy0, sy1) <= h + 1)
    )
    if not on_screen.any():
        return
    sx0, sy0, invz0 = sx0[on_screen], sy0[on_screen], invz0[on_screen]
    sx1, sy1, invz1 = sx1[on_screen], sy1[on_screen], invz1[on_screen]

    steps = np.ceil(np.maximum(np.abs(sx1 - sx0), np.abs(sy1 - sy0))).astype(np.int64)
    steps = np.clip(steps, 1, max(w, h) * 2)
    counts = steps + 1
    prefix = np.cumsum(counts)
    total = int(prefix[-1])
    if total == 0:
        return

    col = np.array(color, dtype=np.uint8)
    batch = 450_000
    for start in range(0, total, batch):
        end = min(start + batch, total)
        idx = np.arange(start, end, dtype=np.int64)
        seg_id = np.searchsorted(prefix, idx, side="right")
        local = idx - (prefix[seg_id] - counts[seg_id])
        t = local.astype(np.float64) / steps[seg_id].astype(np.float64)

        px = np.rint(sx0[seg_id] + (sx1[seg_id] - sx0[seg_id]) * t).astype(np.int64)
        py = np.rint(sy0[seg_id] + (sy1[seg_id] - sy0[seg_id]) * t).astype(np.int64)
        in_bounds = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        if not in_bounds.any():
            continue
        px = px[in_bounds]
        py = py[in_bounds]
        seg_id = seg_id[in_bounds]
        t = t[in_bounds]

        invz = invz0[seg_id] + (invz1[seg_id] - invz0[seg_id]) * t
        z_edge = 1.0 / np.maximum(invz, 1e-12)
        z_ref = z_near[py, px]
        # Visible if pixel has no geometry (inf) or edge is in front of / on front surface
        vis = np.isinf(z_ref) | (z_edge <= z_ref * (1.0 + depth_bias) + 0.008)
        if not vis.any():
            continue
        vx = px[vis]
        vy = py[vis]

        if blend_max:
            canvas[vy, vx] = np.maximum(canvas[vy, vx], col)
        else:
            canvas[vy, vx] = col

        if thick:
            # Subtle 1px horizontal/vertical phosphor thickening on bright lines
            vx1 = np.minimum(vx + 1, w - 1)
            vy1 = np.minimum(vy + 1, h - 1)
            half_col = (col.astype(np.uint16) * 2 // 3).astype(np.uint8)
            canvas[vy, vx1] = np.maximum(canvas[vy, vx1], half_col)
            canvas[vy1, vx] = np.maximum(canvas[vy1, vx], half_col)


def _floor_grid_segments(bmin: np.ndarray, bmax: np.ndarray, pad: float = 0.65) -> np.ndarray:
    """Build a crisp XZ phosphor floor grid beneath the monument at y = bounds_min.y."""
    span = float(max(bmax[0] - bmin[0], bmax[2] - bmin[2], 4.0))
    step = 10.0 ** math.floor(math.log10(max(span / 12.0, 0.25)))
    if span / step > 22:
        step *= 2.0
    elif span / step < 7:
        step *= 0.5
    cx = 0.5 * (bmin[0] + bmax[0])
    cz = 0.5 * (bmin[2] + bmax[2])
    half = span * (0.5 + pad)
    x0 = math.floor((cx - half) / step) * step
    x1 = math.ceil((cx + half) / step) * step
    z0 = math.floor((cz - half) / step) * step
    z1 = math.ceil((cz + half) / step) * step
    y = float(bmin[1]) - 0.01

    segs = []
    x = x0
    while x <= x1 + 1e-6:
        segs.append([[x, y, z0], [x, y, z1]])
        x += step
    z = z0
    while z <= z1 + 1e-6:
        segs.append([[x0, y, z], [x1, y, z]])
        z += step
    return np.asarray(segs, dtype=np.float32)


def _draw_axis_triad(
    img: Image.Image,
    right: np.ndarray,
    down: np.ndarray,
    *,
    origin: tuple[int, int] | None = None,
    length: int = 34,
) -> None:
    """Draw BlockN's green phosphor X/Y/Z axis triad in the bottom-left viewport corner."""
    w, h = img.size
    ox, oy = origin if origin is not None else (52, h - 46)
    draw = ImageDraw.Draw(img)
    font = mono_font(12, "bold")
    axes = [
        ("X", np.array([1.0, 0.0, 0.0])),
        ("Y", np.array([0.0, 1.0, 0.0])),
        ("Z", np.array([0.0, 0.0, 1.0])),
    ]
    for label, vec in axes:
        dx = float(np.dot(vec, right)) * length
        dy = float(np.dot(vec, down)) * length
        ex, ey = int(round(ox + dx)), int(round(oy + dy))
        draw.line([(ox, oy), (ex, ey)], fill=PHOSPHOR, width=2)
        draw.text((ex + (4 if dx >= 0 else -11), ey + (-7 if dy < 0 else 2)), label, font=font, fill=PHOSPHOR)


def _clip_segments_plane(
    segs: np.ndarray,
    axis: int,
    val: float,
    keep_le: bool = True,
) -> np.ndarray:
    """Clip 3D line segments (M, 2, 3) cleanly against x/y/z <= val (or >= val)."""
    if len(segs) == 0:
        return segs
    d = (val - segs[:, :, axis]) if keep_le else (segs[:, :, axis] - val)
    in0 = d[:, 0] >= 0.0
    in1 = d[:, 1] >= 0.0
    keep = in0 | in1
    if not keep.any():
        return np.zeros((0, 2, 3), dtype=np.float32)
    out = segs[keep].copy()
    dk = d[keep]
    k0 = in0[keep]
    k1 = in1[keep]

    c0 = (~k0) & k1
    if c0.any():
        denom = dk[c0, 0] - dk[c0, 1]
        t = np.where(np.abs(denom) > 1e-12, dk[c0, 0] / denom, 0.0).astype(np.float32)
        out[c0, 0] = out[c0, 0] + (out[c0, 1] - out[c0, 0]) * t[:, None]

    c1 = k0 & (~k1)
    if c1.any():
        denom = dk[c1, 0] - dk[c1, 1]
        t = np.where(np.abs(denom) > 1e-12, dk[c1, 0] / denom, 0.0).astype(np.float32)
        out[c1, 1] = out[c1, 0] + (out[c1, 1] - out[c1, 0]) * t[:, None]

    return out


def _clip_triangles_plane(
    tris: np.ndarray,
    axis: int,
    val: float,
    keep_le: bool = True,
) -> np.ndarray:
    """Exact half-space clipping of triangles (T, 3, 3) against x/y/z <= val (or >= val)."""
    if len(tris) == 0:
        return tris
    d = (val - tris[:, :, axis]) if keep_le else (tris[:, :, axis] - val)
    inside = d >= 0.0
    cnt = inside.sum(axis=1)
    parts: list[np.ndarray] = []

    m3 = cnt == 3
    if m3.any():
        parts.append(tris[m3])

    m1 = cnt == 1
    if m1.any():
        t1 = tris[m1]
        d1 = d[m1]
        i0 = np.argmax(inside[m1], axis=1)
        i1 = (i0 + 1) % 3
        i2 = (i0 + 2) % 3
        rows = np.arange(len(t1))
        a, b, c = t1[rows, i0], t1[rows, i1], t1[rows, i2]
        da, db, dc = d1[rows, i0], d1[rows, i1], d1[rows, i2]
        tab = (da / np.where(np.abs(da - db) > 1e-12, da - db, 1.0)).astype(np.float32)[:, None]
        tac = (da / np.where(np.abs(da - dc) > 1e-12, da - dc, 1.0)).astype(np.float32)[:, None]
        ab = a + (b - a) * tab
        ac = a + (c - a) * tac
        parts.append(np.stack((a, ab, ac), axis=1))

    m2 = cnt == 2
    if m2.any():
        t2 = tris[m2]
        d2 = d[m2]
        o0 = np.argmin(inside[m2], axis=1)
        i1 = (o0 + 1) % 3
        i2 = (o0 + 2) % 3
        rows = np.arange(len(t2))
        c, a, b = t2[rows, o0], t2[rows, i1], t2[rows, i2]
        dc, da, db = d2[rows, o0], d2[rows, i1], d2[rows, i2]
        tca = (da / np.where(np.abs(da - dc) > 1e-12, da - dc, 1.0)).astype(np.float32)[:, None]
        tcb = (db / np.where(np.abs(db - dc) > 1e-12, db - dc, 1.0)).astype(np.float32)[:, None]
        ca = a + (c - a) * tca
        cb = b + (c - b) * tcb
        parts.append(np.stack((a, b, cb), axis=1))
        parts.append(np.stack((a, cb, ca), axis=1))

    if not parts:
        return np.zeros((0, 3, 3), dtype=np.float32)
    out = np.concatenate(parts, axis=0)
    # Drop zero-area degenerate slivers created when a triangle grazes the cut plane
    e1 = out[:, 1] - out[:, 0]
    e2 = out[:, 2] - out[:, 0]
    area2 = np.sum(np.cross(e1, e2) ** 2, axis=1)
    return out[area2 > 1e-12]


def render_phosphor_view(
    source,
    width: int = 1280,
    height: int = 720,
    *,
    view: Sequence[float] = DEFAULT_VIEW,
    hfov: float = 34.0,
    margin: float = 1.04,
    y_shift: float = 0.0,
    clip_axis: str | None = None,
    clip_at: float | None = None,
    clip_keep: str = "le",
    progress: float = 1.0,
    frontier_band: float = 0.045,
    show_grid: bool = True,
    show_axes: bool = True,
    bloom: bool = True,
    thick_edges: bool = False,
    dim_alpha: float = 1.0,
    eye_override: np.ndarray | None = None,
    target_override: np.ndarray | None = None,
) -> Image.Image:
    """Render one hidden-line P1 green phosphor wireframe view on pure ``#000000`` black."""
    model = load_geometry(source)

    tris = model.triangles
    feat = model.feature_edges
    dim = model.dim_edges

    # Optional architectural section cut plane (exact half-space clipping)
    if clip_axis is not None and clip_at is not None:
        ax = {"x": 0, "y": 1, "z": 2}[clip_axis.lower()]
        keep_le = clip_keep == "le"
        tris = _clip_triangles_plane(tris, ax, float(clip_at), keep_le=keep_le)
        feat = _clip_segments_plane(feat, ax, float(clip_at), keep_le=keep_le)
        dim = _clip_segments_plane(dim, ax, float(clip_at), keep_le=keep_le)

    # Optional bottom-to-top member placement growth animation (matching historic_architects_preview.gif)
    hot_feat = np.zeros((0, 2, 3), dtype=np.float32)
    if progress < 0.9999:
        p = max(0.0, min(1.0, float(progress)))
        y0, y1 = float(model.bounds_min[1]), float(model.bounds_max[1])
        h_span = max(y1 - y0, 1e-4)
        y_cut = y0 + h_span * p
        y_hot = y_cut - h_span * max(frontier_band, 0.01)

        tris = _clip_triangles_plane(tris, 1, y_cut, keep_le=True)
        dim = _clip_segments_plane(dim, 1, y_cut, keep_le=True)
        feat_vis = _clip_segments_plane(feat, 1, y_cut, keep_le=True)
        hot_feat = _clip_segments_plane(feat_vis, 1, y_hot, keep_le=False)
        feat = _clip_segments_plane(feat_vis, 1, y_hot, keep_le=True)

    if eye_override is not None and target_override is not None:
        eye = np.asarray(eye_override, dtype=np.float64)
        target = np.asarray(target_override, dtype=np.float64)
    else:
        eye, target = frame_camera(
            model.bounds_min,
            model.bounds_max,
            view,
            width=width,
            height=height,
            hfov=hfov,
            margin=margin,
            y_shift=y_shift,
        )

    right, down, forward = _camera_basis(eye, target)
    focal = 0.5 * width / math.tan(math.radians(0.5 * hfov))

    # 1. Hidden-line Z-buffer via core.architecture.projection.perspective
    if len(tris) > 0:
        depth, _ = perspective(tris, eye, target, width, height, hfov=hfov, near=0.05)
        z_near = _min_depth_3x3(depth)
    else:
        z_near = np.full((height, width), np.inf, dtype=np.float64)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    # 2. Phosphor XZ floor grid (occluded cleanly behind opaque building faces)
    if show_grid:
        grid_segs = _floor_grid_segments(model.bounds_min, model.bounds_max)
        _draw_z_segments(
            canvas, z_near, grid_segs, eye, right, down, forward, focal,
            PHOSPHOR_GRID, depth_bias=0.002, thick=False, blend_max=True,
        )

    # 3. Dim interior tessellation edges (#0d4f21)
    if len(dim) > 0:
        _draw_z_segments(
            canvas, z_near, dim, eye, right, down, forward, focal,
            PHOSPHOR_DIM, depth_bias=0.0035, thick=False, blend_max=True,
        )

    # 4. Bright P1 green phosphor feature-edge traces (#00ff41)
    if len(feat) > 0:
        _draw_z_segments(
            canvas, z_near, feat, eye, right, down, forward, focal,
            PHOSPHOR, depth_bias=0.0045, thick=thick_edges, blend_max=True,
        )

    # 5. Active growth frontier highlight (hot CRT white-green #cdffd7)
    if len(hot_feat) > 0:
        _draw_z_segments(
            canvas, z_near, hot_feat, eye, right, down, forward, focal,
            PHOSPHOR_HOT, depth_bias=0.0055, thick=False, blend_max=True,
        )

    img = Image.fromarray(canvas, mode="RGB")

    # 6. Subtle P1 CRT phosphor optical bloom on bright traces
    if bloom:
        arr = np.asarray(img, dtype=np.float32)
        bright_mask = arr[:, :, 1] > 150.0
        if bright_mask.any():
            glow_src = np.zeros_like(arr)
            glow_src[bright_mask] = arr[bright_mask]
            glow_img = Image.fromarray(glow_src.astype(np.uint8), mode="RGB").filter(
                ImageFilter.GaussianBlur(radius=1.8)
            )
            glow = np.asarray(glow_img, dtype=np.float32)
            out = np.clip(arr + glow * 0.28, 0.0, 255.0).astype(np.uint8)
            img = Image.fromarray(out, mode="RGB")

    if dim_alpha < 0.999:
        arr = (np.asarray(img, dtype=np.float32) * max(0.0, float(dim_alpha))).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

    if show_axes:
        _draw_axis_triad(img, right, down)

    return img


def render_phosphor_plate(
    source,
    title: str,
    subtitle: str,
    output_path: str | Path,
    *,
    command: str | None = None,
    quality_status: str = "PASS",
    size: tuple[int, int] = (1600, 1080),
    views: Sequence[tuple[str, dict]] | None = None,
) -> Path:
    """Compose an official 4-panel BlockN P1 green phosphor technical plate on ``#000000``."""
    model = load_geometry(source)
    w, h = size
    sheet = Image.new("RGB", (w, h), VIEWPORT_BG)
    draw = ImageDraw.Draw(sheet)

    header_h = 84
    footer_h = 46
    pad = 16
    gap = 12
    panel_w = (w - 2 * pad - gap) // 2
    panel_h = (h - header_h - footer_h - gap) // 2
    label_h = 26

    # Top header bar (pure black + P1 green monospace telemetry)
    draw.text((pad, 14), f"BLOCKN // {title.upper()}", font=mono_font(24, "bold"), fill=PHOSPHOR)
    draw.text((pad, 48), subtitle, font=mono_font(14, "regular"), fill=PHOSPHOR_SOFT)

    ext = model.extents
    stat_r1 = f"{model.member_count:,} MEMBERS  ·  {model.face_count:,} TRIS  ·  QUALITY {quality_status.upper()}"
    stat_r2 = f"DIM {ext[0]:.1f}m × {ext[1]:.1f}m × {ext[2]:.1f}m" + (f"  ·  {command}" if command else "")
    f_r1 = mono_font(15, "bold")
    f_r2 = mono_font(13, "regular")
    w1 = draw.textlength(stat_r1, font=f_r1)
    w2 = draw.textlength(stat_r2, font=f_r2)
    draw.text((w - pad - w1, 18), stat_r1, font=f_r1, fill=PHOSPHOR)
    draw.text((w - pad - w2, 48), stat_r2, font=f_r2, fill=PHOSPHOR_DIM_TEXT)
    draw.line([(pad, header_h - 6), (w - pad, header_h - 6)], fill=PHOSPHOR_RULE, width=1)

    c = model.center
    if views is None:
        views = [
            ("01 / ISOMETRIC WIREFRAME", dict(view=(-1.95, 1.18, -2.45), hfov=34.0, margin=1.03)),
            ("02 / OPPOSITE ELEVATION", dict(view=(2.1, 1.05, 2.2), hfov=34.0, margin=1.03)),
            (
                "03 / AXIAL SECTION CUT",
                dict(view=(0.01, 0.22, -3.2), hfov=30.0, margin=1.04, clip_axis="z", clip_at=float(c[2]), clip_keep="ge"),
            ),
            (
                "04 / CROWN & STRUCTURAL DETAIL",
                dict(view=(-1.25, 0.65, -1.6), hfov=26.0, margin=0.78, y_shift=0.14),
            ),
        ]

    lbl_font = mono_font(13, "bold")
    for idx, (label, kwargs) in enumerate(views[:4]):
        col = idx % 2
        row = idx // 2
        x = pad + col * (panel_w + gap)
        y = header_h + row * (panel_h + gap)
        draw.rectangle([(x, y), (x + panel_w - 1, y + panel_h - 1)], outline=PHOSPHOR_RULE, width=1)
        draw.rectangle([(x + 1, y + 1), (x + panel_w - 2, y + label_h)], fill=PHOSPHOR_HUD_BG)
        draw.line([(x, y + label_h), (x + panel_w - 1, y + label_h)], fill=PHOSPHOR_RULE, width=1)
        draw.text((x + 10, y + 5), label, font=lbl_font, fill=PHOSPHOR)

        img = render_phosphor_view(
            model,
            panel_w - 2,
            panel_h - label_h - 2,
            show_axes=(idx == 0),
            **kwargs,
        )
        sheet.paste(img, (x + 1, y + label_h + 1))

    # Footer bar
    fy = h - footer_h + 10
    draw.line([(pad, fy - 6), (w - pad, fy - 6)], fill=PHOSPHOR_RULE, width=1)
    draw.text(
        (pad, fy + 4),
        "P1 PHOSPHOR HIDDEN-LINE WIREFRAME  ·  REAL COMPILED GEOMETRY  ·  github.com/newjordan/BlockN",
        font=mono_font(12, "regular"),
        fill=PHOSPHOR_DIM_TEXT,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, optimize=True)
    return out


def render_phosphor_sheet(
    items: Sequence[tuple[str, object]],
    output_path: str | Path,
    *,
    columns: int = 4,
    cell: tuple[int, int] = (560, 380),
    title: str | None = None,
    subtitle: str | None = None,
) -> Path:
    """Compose a multi-monument P1 green phosphor contact sheet matching historic_architects_all.png."""
    cw, ch = cell
    gap = 10
    label_h = 26
    pad = 16
    header_h = 74 if title else 0
    rows = (len(items) + columns - 1) // columns
    w = 2 * pad + columns * cw + (columns - 1) * gap
    h = header_h + 2 * pad + rows * (ch + label_h) + (rows - 1) * gap

    sheet = Image.new("RGB", (w, h), VIEWPORT_BG)
    draw = ImageDraw.Draw(sheet)

    if title:
        draw.text((pad, 14), title, font=mono_font(24, "bold"), fill=PHOSPHOR)
        if subtitle:
            draw.text((pad, 46), subtitle, font=mono_font(14, "regular"), fill=PHOSPHOR_SOFT)
        draw.line([(pad, header_h - 4), (w - pad, header_h - 4)], fill=PHOSPHOR_RULE, width=1)

    lfont = mono_font(13, "regular")
    for idx, (label, src) in enumerate(items):
        model = load_geometry(src)
        col = idx % columns
        row = idx // columns
        x = pad + col * (cw + gap)
        y = header_h + pad + row * (ch + label_h + gap)
        full_label = f"{label} [{model.member_count:,} members, pass]"
        draw.text((x + 2, y + 3), full_label, font=lfont, fill=PHOSPHOR_SOFT)
        draw.line([(x, y + label_h - 3), (x + cw, y + label_h - 3)], fill=PHOSPHOR_RULE, width=1)
        tile = render_phosphor_view(model, cw, ch, show_axes=False, show_grid=True, bloom=True)
        sheet.paste(tile, (x, y + label_h))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, optimize=True)
    return out
