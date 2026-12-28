"""Shared GLB export, watertight reload verification, and 4-panel sheet renderer for neon cathedrals."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection

OUT = Path("build/neon-showcase/cathedrals")

CATHEDRAL_COLORS = {
    # Masonry & stone
    "limestone": "dfd4be",
    "ashlar": "d6c9b0",
    "plinth": "9d9484",
    "buttress": "cfc1a7",
    "vault": "ece3cf",
    "rib": "c8b89a",
    "carving": "e7dcc3",
    "tracery": "c4b59b",
    "shaft": "b9ab94",
    "marble_white": "f2eee4",
    "marble_green": "3c5749",
    "marble_pink": "c99b8e",
    "travertine": "e2d5be",
    "granite": "88837b",
    "cliff": "6b655c",
    "terracotta": "b65336",
    "brick": "9e4a35",
    "brick_header": "cf7551",
    # Roofs & metalwork
    "slate": "3f4c5e",
    "lead": "52606e",
    "copper": "4f8572",
    "bronze": "5d472c",
    "gold": "ebb846",
    "timber": "7d5536",
    "oak": "6c462b",
    # Stained glass & polychromy
    "glass_blue": "224fa8",
    "glass_red": "b52734",
    "glass_gold": "e4ac32",
    "glass_violet": "6a3994",
    "glass_emerald": "257c59",
    "paint_blue": "1d3a78",
    "paint_red": "8f292c",
    "floor_light": "e5dcc8",
    "floor_dark": "4b4946",
    "foliage": "4e6f41",
    "water": "4a6b7d",
}

VARY_ROLES = {
    "limestone",
    "ashlar",
    "buttress",
    "vault",
    "slate",
    "terracotta",
    "brick",
    "granite",
    "cliff",
    "travertine",
    "lead",
}


def _jitter_hex(hex_color, idx, amp=6):
    shift = (idx * 17 % (2 * amp + 1)) - amp
    raw = bytes.fromhex(hex_color)
    return bytes(max(0, min(255, c + shift)) for c in raw).hex()


def export_glb(path, builder, palette=None):
    """Export (role, mesh) stream to a deduplicated GLB without welding independent members."""
    colors = dict(CATHEDRAL_COLORS)
    if palette:
        colors.update(palette)
    scene = trimesh.Scene()
    materials, instances = {}, {}
    count = 0
    for i, (role, mesh) in enumerate(builder()):
        count += 1
        color = colors.get(role, "d6c9b0")
        if role in VARY_ROLES:
            color = _jitter_hex(color, i, amp=6 if role in ("cliff", "granite", "brick") else 4)
        if color not in materials:
            metallic = 0.45 if role in ("gold", "bronze") else 0.0
            rough = 0.35 if role.startswith("glass_") or role == "gold" else 0.82
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + "ff")),
                metallicFactor=metallic,
                roughnessFactor=rough,
            )
        mesh.visual = trimesh.visual.TextureVisuals(material=materials[color])
        name = f"{path.stem}.{role}.{i}"
        origin = mesh.vertices[0].copy()
        mesh.apply_translation(-origin)
        signature = (color, mesh.vertices.round(6).tobytes(), mesh.faces.tobytes())
        transform = trimesh.transformations.translation_matrix(origin)
        if signature in instances:
            scene.graph.update(frame_to=name, matrix=transform, geometry=instances[signature])
        else:
            instances[signature] = name
            scene.add_geometry(mesh, node_name=name, geom_name=name, transform=transform)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(path)
    return count


def reload_glb(path):
    """Reload exported GLB, verify every unique member is a watertight volume, and shade triangles."""
    scene = trimesh.load_scene(path, process=False)
    triangles, colors, roles = [], [], []
    verified = set()
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        m = scene.geometry[key]
        if key not in verified:
            assert m.is_volume, f"Non-watertight member in GLB: {node}"
            verified.add(key)
        triangles.append(trimesh.transform_points(m.vertices, matrix)[m.faces])
        colors.extend([m.visual.material.main_color[:3]] * len(m.faces))
        roles.extend([node.split(".")[1]] * len(m.faces))
    tri = np.concatenate(triangles)
    normals = trimesh.triangles.normals(tri)[0]
    sun = trimesh.unitize([-0.55, 0.72, -0.42])
    fill = trimesh.unitize([0.62, 0.35, 0.68])
    shade = 0.50 + 0.48 * np.maximum(0.0, normals @ sun) + 0.14 * np.maximum(0.0, normals @ fill)
    rgb = np.array(colors, dtype=float) * shade[:, None]
    print(f"{path.stem}: {len(triangles)} solid members ({len(verified)} unique); {len(tri)} triangles")
    return tri, rgb, np.array(roles), len(triangles)


def render_view(triangles, colors, direction, center, span, size=(1200, 1200), cut=None, bg=(236, 232, 222)):
    """Orthographic CPU rasterization with optional half-space section cut and depth-edge creases."""
    w, h = size
    eye = trimesh.unitize(direction)
    right = trimesh.unitize(np.cross([0, 1, 0], eye))
    down = np.cross(right, eye)
    if cut is not None:
        axis, limit = cut
        if isinstance(axis, str):
            # Support '-z', '+z', '-x', '+x', '-y', '+y'
            sign = -1.0 if axis.startswith("-") else 1.0
            ax_idx = {"x": 0, "y": 1, "z": 2}[axis[-1]]
            ordered = triangles.copy()
            if ax_idx == 0:
                ordered = ordered[:, :, [2, 1, 0]]
            elif ax_idx == 1:
                ordered = ordered[:, :, [0, 2, 1]]
            if sign < 0:
                ordered[:, :, 2] *= -1.0
                clipped, source = projection._clip_near(ordered, -limit)
                clipped[:, :, 2] *= -1.0
            else:
                clipped, source = projection._clip_near(ordered, limit)
            if ax_idx == 0:
                triangles = clipped[:, :, [2, 1, 0]]
            elif ax_idx == 1:
                triangles = clipped[:, :, [0, 2, 1]]
            else:
                triangles = clipped
            colors = colors[source]
        else:
            ordered = triangles[:, :, [2, 1, 0]] if axis == 0 else triangles
            clipped, source = projection._clip_near(ordered, limit)
            triangles = clipped[:, :, [2, 1, 0]] if axis == 0 else clipped
            colors = colors[source]
    points = (triangles - center) @ np.column_stack((right, down, eye)) * (w / span)
    points += [w / 2.0, h / 2.0, 0.0]
    with np.errstate(invalid="ignore"):
        z, ids = projection.raster(points, w, h)
    rgb = colors[ids]
    depth = np.where(ids < 0, -1e5, z)
    edges = np.maximum.reduce([np.roll(depth, i, axis=a) - depth for a in (0, 1) for i in (-2, 2)])
    rgb *= (1.0 - 0.34 * np.clip(edges / 3.8, 0.0, 1.0))[:, :, None]
    rgb[ids < 0] = bg
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"))


def render_sheet(slug, title, tri, rgb, views, filters=None, out_dir=OUT):
    """Render 4 individual plates plus 1200x1260 2x2 architectural comparison sheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (1200, 1260), "#1f252e")
    draw = ImageDraw.Draw(sheet)
    for i, (label, eye, center, span, cut) in enumerate(views):
        keep = filters(i) if filters is not None else np.ones(len(tri), bool)
        img = render_view(tri[keep], rgb[keep], eye, center, span, (1200, 1200), cut)
        img.save(out_dir / f"{slug}-{label}.png")
        x, y = (i % 2) * 600, (i // 2) * 630
        sheet.paste(img.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 14, y + 605), f"0{i + 1}  /  {title.upper()}  /  {label.upper()}", fill="#ece6d8", font_size=15)
    sheet_path = out_dir / f"{slug}.png"
    sheet.save(sheet_path)
    return sheet_path
