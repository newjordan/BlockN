"""Shared GLB export, watertight reload check, and 4-panel PNG plate renderer for neon citadels."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection

OUT = Path('build/neon-showcase/citadels')

BASE_PALETTE = dict(
    # Masonry & stone
    ashlar='cfc2a8',
    limestone='d9cfb8',
    sandstone='c8ab82',
    darkstone='756d63',
    basalt='56534f',
    talus='baa98c',
    quoin='dfd4be',
    trim='e3d9c6',
    coping='dcd2bc',
    corbel='9e927f',
    voussoir='dfd3ba',
    keystone='e8dec6',
    vault='bfb39b',
    rib='dfd5c0',
    flagstone='9c9486',
    stair='d6cab2',
    plaster='ece5d3',
    # Roofs & metals
    slate='3e4f63',
    blueslate='2f435c',
    terracotta='a6563b',
    shingle='7a593d',
    copper='5c8c78',
    gold='d6a844',
    iron='2c2e33',
    # Timber
    timber='69452a',
    hoard='8b613c',
    oak='7b5231',
    # Terrain & water
    bedrock='7f786c',
    cliff='72685b',
    earth='6f7a53',
    glacis='7a855c',
    water='3c708a',
    moat='35657d',
)

JITTER_ROLES = {
    'ashlar', 'limestone', 'sandstone', 'darkstone', 'basalt', 'talus',
    'slate', 'blueslate', 'terracotta', 'flagstone', 'vault', 'voussoir',
    'bedrock', 'cliff', 'hoard', 'shingle',
}


def _jitter_hex(color_hex: str, i: int, amp: int = 8) -> str:
    raw = bytes.fromhex(color_hex)
    shift = ((i * 29 + (i // 7) * 13) % (2 * amp + 1)) - amp
    return bytes(max(0, min(255, c + shift)) for c in raw).hex()


def export_citadel(path: Path, builder, palette: dict[str, str] | None = None) -> int:
    """Export `(role, trimesh.Trimesh)` stream to instanced GLB; returns member count."""
    colors = dict(BASE_PALETTE)
    if palette:
        colors.update(palette)
    scene = trimesh.Scene()
    materials, instances = {}, {}
    count = 0
    for i, (role, mesh) in enumerate(builder()):
        count += 1
        base = colors.get(role, 'b8ab96')
        color = _jitter_hex(base, i, 7 if role != 'slate' else 5) if role in JITTER_ROLES else base
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.18 if role in ('iron', 'gold', 'copper') else 0.0,
                roughnessFactor=0.55 if role in ('water', 'moat', 'gold') else 0.86,
            )
        m = mesh.copy()
        m.visual = trimesh.visual.TextureVisuals(material=materials[color])
        name = f'{path.stem}.{role}.{i}'
        origin = m.vertices[0].copy()
        m.apply_translation(-origin)
        sig = (color, m.vertices.round(6).tobytes(), m.faces.tobytes())
        transform = trimesh.transformations.translation_matrix(origin)
        if sig in instances:
            scene.graph.update(frame_to=name, matrix=transform, geometry=instances[sig])
        else:
            instances[sig] = name
            scene.add_geometry(m, node_name=name, geom_name=name, transform=transform)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(path)
    return count


def reload_citadel(path: Path):
    """Reload GLB, verify every unique geometry is watertight (`is_volume`), and shade triangles."""
    scene = trimesh.load_scene(path, process=False)
    triangles, colors, roles = [], [], []
    verified = set()
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        m = scene.geometry[key]
        if key not in verified:
            assert m.is_volume, f'non-watertight member: {node}'
            verified.add(key)
        triangles.append(trimesh.transform_points(m.vertices, matrix)[m.faces])
        c = m.visual.material.main_color[:3]
        colors.append(np.broadcast_to(c, (len(m.faces), 3)))
        roles.extend([node.split('.')[1]] * len(m.faces))
    tri = np.concatenate(triangles)
    normals = trimesh.triangles.normals(tri)[0]
    sun = trimesh.unitize([-0.55, 0.72, -0.42])
    fill = trimesh.unitize([0.65, 0.35, 0.55])
    shade = 0.52 + 0.44 * np.maximum(0.0, normals @ sun) + 0.14 * np.maximum(0.0, normals @ fill)
    rgb = np.concatenate(colors) * shade[:, None]
    print(f'{path.stem}: {len(triangles)} solid members ({len(verified)} unique); {len(tri)} triangles')
    return tri, rgb, np.array(roles)


def render_ortho(triangles, colors, direction, center, span, size=(1200, 900), cut=None, bg=(234, 229, 217)):
    """Orthographic rasterizer with optional plane clip and crisp architectural edge darkening."""
    w, h = size
    eye = trimesh.unitize(direction)
    right = trimesh.unitize(np.cross([0.0, 1.0, 0.0], eye))
    down = np.cross(right, eye)
    if cut is not None:
        axis, limit = cut
        if axis == 0:
            ordered = triangles[:, :, [2, 1, 0]]
            clipped, source = projection._clip_near(ordered, limit)
            triangles = clipped[:, :, [2, 1, 0]]
        elif axis == 1:
            ordered = triangles[:, :, [0, 2, 1]]
            clipped, source = projection._clip_near(ordered, limit)
            triangles = clipped[:, :, [0, 2, 1]]
        else:
            triangles, source = projection._clip_near(triangles, limit)
        colors = colors[source]
    if len(triangles) == 0:
        return Image.new('RGB', (w, h), bg)
    points = (triangles - center) @ np.column_stack((right, down, eye)) * (w / span)
    points += [w / 2.0, h / 2.0, 0.0]
    with np.errstate(invalid='ignore'):
        z, ids = projection.raster(points, w, h)
    rgb = colors[ids]
    depth = np.where(ids < 0, -1e5, z)
    edges = np.maximum.reduce([np.roll(depth, d, axis=a) - depth for a in (0, 1) for d in (-2, 2)])
    rgb *= (1.0 - 0.32 * np.clip(edges / 3.5, 0.0, 1.0))[:, :, None]
    rgb[ids < 0] = bg
    return Image.fromarray(rgb.clip(0, 255).astype('uint8'))


def make_four_panel_sheet(slug: str, title: str, tri, rgb, views, filters=None, out_dir: Path = OUT):
    """Render 4 reloaded-GLB panels (exterior, interior, section, detail) and stitch into `<slug>.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_w, panel_h = 800, 600
    bar_h = 34
    sheet = Image.new('RGB', (panel_w * 2, (panel_h + bar_h) * 2), '#1f252b')
    draw = ImageDraw.Draw(sheet)
    for i, (label, direction, center, span, cut) in enumerate(views):
        keep = filters(i) if filters is not None else np.ones(len(tri), bool)
        img = render_ortho(tri[keep], rgb[keep], direction, center, span, size=(1200, 900), cut=cut)
        img.save(out_dir / f'{slug}-{label}.png')
        x = (i % 2) * panel_w
        y = (i // 2) * (panel_h + bar_h)
        sheet.paste(img.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (x, y))
        draw.text(
            (x + 16, y + panel_h + 7),
            f'0{i + 1}  /  {title.upper()}  /  {label.upper()}',
            fill='#ece6d6',
            font_size=16,
        )
    sheet_path = out_dir / f'{slug}.png'
    sheet.save(sheet_path)
    return sheet_path
