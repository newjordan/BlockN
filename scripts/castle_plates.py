"""Run with python -m scripts.castle_plates NAME [--reload] from the repository."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import BuildRequest, build, projection
from core.architecture.io import export_mesh_artifact

OUT = Path('build/apprenticeship/castles-showcase')


def geometry(path, exclude=(), *, inks=None, face_counts=None):
    scene = trimesh.load_scene(path, process=False)
    faces, colors, bounds = [], [], []
    for node in scene.graph.nodes_geometry:
        if any(f".{role}." in node for role in exclude):
            continue
        matrix, key = scene.graph[node]
        mesh = scene.geometry[key]
        v = trimesh.transform_points(mesh.vertices, matrix)
        faces.append(v[mesh.faces])
        if face_counts is not None:
            face_counts.append(len(mesh.faces))
        color = mesh.visual.material.main_color[:3]
        if inks:
            color = inks.get(node.split('.')[1], color)
        colors.append(np.broadcast_to(color, (len(mesh.faces), 3)))
        bounds.append([v.min(0), v.max(0)])
    triangles = np.concatenate(faces)
    normals = trimesh.triangles.normals(triangles)[0]
    shade = .60 + .49 * np.maximum(0, normals @ [-.55, .72, -.42])
    rgb = np.concatenate(colors) * shade[:, None]
    return triangles, rgb, np.array(bounds)


def view(triangles, colors, direction, center, span, size, cut=None):
    w, h = size
    eye = trimesh.unitize(direction)
    right = trimesh.unitize(np.cross([0, 1, 0], eye))
    down = np.cross(right, eye)
    if cut is not None:
        axis, limit = cut
        ordered = triangles[:, :, [2, 1, 0]] if axis == 0 else triangles
        clipped, source = projection._clip_near(ordered, limit)
        triangles = clipped[:, :, [2, 1, 0]] if axis == 0 else clipped
        colors = colors[source]
    points = (triangles - center) @ np.column_stack((right, down, eye)) * (w / span)
    points += [w / 2, h / 2, 0]
    with np.errstate(invalid="ignore"):  # edge-on triangles in orthogonal sections
        z, ids = projection.raster(points, w, h)
    rgb = colors[ids]
    depth = np.where(ids < 0, -1e5, z)
    edges = np.maximum.reduce([np.roll(depth, i, axis=a) - depth for a in (0, 1) for i in (-2, 2)])
    rgb *= (1 - .34 * np.clip(edges / 4, 0, 1))[:, :, None]
    rgb[ids < 0] = (236, 231, 217)
    return Image.fromarray(rgb.clip(0, 255).astype('uint8'))


def plates(name, reload_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{name}.glb'
    if not reload_only:
        result = build(BuildRequest(product='norman-castle', variant='drum-towers', detail='concept',
                                    seed=13, parameters={'variation': 0}))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene, path)
    tri, rgb, boxes = geometry(path)
    low, high = boxes.transpose(1, 0, 2)
    obstructed = (np.minimum(high, [.75, 2.1, -19]) - np.maximum(low, [-.75, .01, -30]) > 1e-5).all(1)
    print(name, len(boxes), 'members;', len(tri), 'faces;', obstructed.sum(), 'gate obstructions')
    sheet = Image.new('RGB', (1800, 1280), '#23272a')
    for i, (label, direction, center, span, cut) in enumerate([
        ('exterior', [-.65, .52, -1], [0, 10, 0], 82, None),
        ('interior', [-.45, .32, -1], [0, 15, 14], 54, (2, 11)),
        ('section', [-1, 0, 0], [0, 15, 0], 65, (0, 0)),
        ('gatehouse', [-.1, .08, -1], [0, 5, -27], 16, None),
    ]):
        im = view(tri, rgb, direction, center, span, (1350, 900), cut)
        im.save(OUT / f'{name}-{label}.png')
        x, y = i % 2 * 900, i // 2 * 640
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x + 20, y + 608), f'NORMAN WARD   /   {name.upper()}   /   {label.upper()}',
                                   fill='white', font_size=17)
    view(tri, rgb, [-1, .45, -.38], [17, 4, -13], 25, (1350, 900), (0, 13)).save(
        OUT / f'{name}-stair.png')
    view(tri, rgb, [-1, .62, -.4], [17, 7, 0], 19, (1350, 900), (0, 12)).save(
        OUT / f"{name}-gallery.png")
    sheet.save(OUT / f'{name}.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--reload', action='store_true')
    args = parser.parse_args()
    plates(args.name, args.reload)
