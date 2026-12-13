"""Measured SVG sections through compiled BlockN members, without re-meshing.

Coordinates on the cut are classified with the negative half space. A plane
on a shared face will therefore show the course on its positive side once.
All coordinates are Y-up metres. No arrangements or image libraries needed.
"""
from __future__ import annotations

from base64 import b64encode
from collections import defaultdict
from html import escape
import math
from pathlib import Path

import numpy as np

from .compiler import BuildResult
from .io import _atomic_write
from .projection import png, raster


# Normal -> drawing right, drawing up. In plan, the common -Z entrance is below.
_VIEW = {'x': (2, 1), 'y': (0, 2), 'z': (0, 1)}


def _contours(mesh, normal, at, right, up):
    """Intersect triangles; join only matching end cuts within this member.

    Using a half-open sign test avoids double outlines at horizontal beds.
    Coincident, opposite lines of a tangent edge cancel. Matching by point
    also handles split vertices along a material or normal seam.
    """
    vertices = np.asarray(mesh.vertices)
    d = vertices[:, normal] - at
    d[np.abs(d) < 1e-9] = 0.
    positive = d > 0
    side = positive[mesh.faces]
    faces = mesh.faces[side.any(axis=1) & ~side.all(axis=1)]
    edges = defaultdict(set)
    for a, b, c in faces:
        # Select the lone vertex on one side: both crossed edges touch it.
        if positive[a] == positive[b]:
            a, c = c, a
        elif positive[a] == positive[c]:
            a, b = b, a
        cut = []
        for q in (b, c):
            # Always interpolate from the positive end. Two adjacent faces
            # often traverse a shared edge in opposite directions.
            i, j = (a, q) if positive[a] else (q, a)
            u = d[i] / (d[i] - d[j])
            p = vertices[i] + u * (vertices[j] - vertices[i])
            cut.append((round(float(p[right]), 8), round(float(p[up]), 8)))
        p, q = cut
        if p != q:
            edges[p] ^= {q}
            edges[q] ^= {p}

    # Do not close gaps on damaged geometry; a fabricated edge would be a
    # misleading survey. One combined even-odd path preserves nested bores.
    result = []
    for start in sorted(edges):
        while edges[start]:
            line = [start]
            while edges[line[-1]]:
                p = line[-1]
                q = min(edges[p])
                edges[p].remove(q)
                edges[q].remove(p)
                line.append(q)
                if q == start:
                    break
            if line[-1] != start:
                raise ValueError('open cut on a non-closed member')
            result.append(line[:-1])
    return result


def _step(length):
    unit = 10 ** math.floor(math.log10(length))
    return next(unit * factor for factor in (1, 2, 5, 10) if unit * factor >= length)


def _grid(lo, hi, tick):
    for i in range(math.ceil(lo / tick), math.floor(hi / tick) + 1):
        yield i * tick


def _underlay(blocks, normal, at, right, up, x, y, width, height):
    """Clip each sample at the cut; keep only surfaces on its far side."""
    normals = np.concatenate([b.mesh.face_normals for b in blocks])
    keep = normals[:, normal] > 1.e-8
    faces = np.concatenate([b.mesh.triangles for b in blocks])[keep]
    ids = np.repeat(np.arange(len(blocks)), [len(b.mesh.faces) for b in blocks])[keep]
    screen = np.stack([x(faces[:, :, right]), y(faces[:, :, up]), faces[:, :, normal]], axis=-1)
    _, index = raster(screen, width, height, clip=at)
    visible = index >= 0
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = [251, 247, 237]
    color = np.array([b.color[:3] for b in blocks])
    light = np.clip(normals[keep] @ [-.55, .72, .23], -.7, 1)
    rgb = color[ids] * (.86 + .18 * light[:, None])
    image[visible] = np.clip(rgb[index[visible]], 0, 255)
    # Grey outlines of boards and masonry meet the solid ink of the cut.
    members = np.full(index.shape, -1)
    members[visible] = ids[index[visible]]
    edge = (members != np.roll(members, 1, axis=0)) | (members != np.roll(members, 1, axis=1))
    image[edge & visible] = [56, 81, 78]
    data = b64encode(png(image)).decode('ascii')
    return (f'<image width="{width}" height="{height}" opacity="0.35" '
            f'xlink:href="data:image/png;base64,{data}"/>')


def section_svg(result: BuildResult, axis: str = 'y', at: float | None = None, *, context=True) -> str:
    """Draw a section of the actual solids, not a projection of their bounds."""
    if axis not in _VIEW:
        raise ValueError('section axis must be x, y or z')
    normal, (right, up) = 'xyz'.index(axis), _VIEW[axis]
    blocks = result.scene.blocks
    if not blocks or len(result.document.placements) != len(blocks):
        raise ValueError('section requires a complete compiled scene')
    bounds = np.array([b.mesh.bounds for b in blocks])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    if at is None:
        at = float((lo[normal] + hi[normal]) / 2)
    if not math.isfinite(at) or at < lo[normal] - 1e-9 or at >= hi[normal]:
        raise ValueError(f'cut must be within {lo[normal]:g} ≤ {axis} < {hi[normal]:g} m')
    cuts = []
    for p, b, (a, z) in zip(result.document.placements, blocks, bounds):
        if a[normal] - 1e-9 <= at < z[normal]:
            try:
                loops = _contours(b.mesh, normal, at, right, up)
            except ValueError as exc:
                raise ValueError(f'{p.id}: {exc}') from exc
            if loops:
                cuts.append((p, loops))
    if not cuts:
        raise ValueError('section intersects no members')

    # All parallel sheets of a model use the same origin and scale. Keep
    # empty space around the cut so displaced pieces remain apparent.
    w, h = hi[right] - lo[right], hi[up] - lo[up]
    scale = min(1280 / w, 930 / h)
    width, height = 1480, max(420, round(250 + scale * h))
    tick = _step(108 / scale)
    mid = (hi + lo) / 2

    def x(u):
        return width / 2 + scale * (u - mid[right])

    def y(v):
        return height / 2 + 18 - scale * (v - mid[up])

    req = result.document.request
    title = escape(req.product.replace('-', ' ').title())
    view = 'Plan' if axis == 'y' else 'Section'
    axes = 'XYZ'[right], 'XYZ'[up]
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" data-axis="{axis}" data-at="{at:.9g}">',
             f'<title>{title} · {view} at {axis} = {at:g} m</title>',
             '<style>text{font:16px monospace;fill:#425956}.name{font:36px serif;fill:#153937}'
             '.piece:hover{fill:#fc8245;stroke:#933b19;stroke-width:1.5}</style>',
             '<rect width="100%" height="100%" fill="#fbf7ed"/>',
             f'<text class="name" x="56" y="63">{title}</text>',
             f'<text x="{width-56}" y="58" text-anchor="end">{view.upper()}   /   {axis.upper()} = {at:g} m</text>',
             f'<path stroke="#47605e" d="M56 85H{width-56} M56 {height-64}H{width-56}"/>']
    if context:
        lines.insert(4, _underlay(blocks, normal, at, right, up, x, y, width, height))
    for mark in _grid(lo[right], hi[right], tick):
        lines.extend([f'<path stroke="#deddd0" d="M{x(mark):.2f} 122V{height-84}"/>',
                      f'<text x="{x(mark):.2f}" y="111" text-anchor="middle">{mark:g}</text>'])
    for mark in _grid(lo[up], hi[up], tick):
        lines.extend([f'<path stroke="#deddd0" d="M92 {y(mark):.2f}H{width-76}"/>',
                      f'<text x="82" y="{y(mark)+5:.2f}" text-anchor="end">{mark:g}</text>'])
    lines.append('<g stroke="#163633" stroke-width="0.68" stroke-linejoin="round" fill-rule="evenodd">')
    for p, loops in cuts:
        path = ''.join('M' + ' '.join(f'{x(u):.4f},{y(v):.4f}' for u, v in loop) + 'Z' for loop in loops)
        member = escape(p.id)
        material = escape(p.substance or p.kind)
        color = '#%02x%02x%02x' % tuple(p.material[:3])
        lines.append(f'<path class="piece" data-id="{member}" data-role="{escape(p.role)}" '
                     f'data-substance="{material}" fill="{color}" d="{path}">'
                     f'<title>{member} · {escape(p.role)} · {material}</title></path>')
    length = tick * scale
    lines.extend(['</g>', f'<text x="56" y="{height-27}">BLOCKN   /   SEED {req.seed}   /   '
                  f'{len(cuts):,} MEMBERS CUT   /   +{axes[0]} RIGHT   +{axes[1]} UP</text>',
                  f'<text x="{width-86-length:.2f}" y="{height-27}" text-anchor="end">{tick:g} m</text>',
                  f'<path stroke="#153937" stroke-width="3" d="M{width-64-length:.2f} {height-39}v12'
                  f'm0 -6h{length:.2f}m0 -6v12"/>', '</svg>'])
    return '\n'.join(lines) + '\n'


def export_section(result: BuildResult, path, *, axis='y', at=None, context=True) -> Path:
    """Write a standalone drawing, retaining the member IDs as SVG attributes."""
    target = Path(path)
    if target.suffix.lower() != '.svg':
        raise ValueError('section output must have an .svg suffix')
    return _atomic_write(target, section_svg(result, axis, at, context=context).encode('utf-8'))
