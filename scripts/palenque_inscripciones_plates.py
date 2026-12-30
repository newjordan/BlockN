"""OPENBLAS_NUM_THREADS=1 python -m scripts.palenque_inscripciones_plates [--reload]"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection
from core.architecture.io import export_mesh_artifact
from core.architecture.palenque_inscripciones import build, route
from core.architecture.prisms import convex_outline
from core.architecture.stone_routes import blocked

OUT = Path("build/apprenticeship/stone-monuments-showcase")
STEM = "palenque_inscripciones"
W, H = 1800, 1200
PAPER = (241, 231, 208)


def reload_mesh(path, expected):
    scene = trimesh.load_scene(path, process=False)
    nodes = scene.graph.nodes_geometry
    if expected is not None:
        assert set(nodes) == expected
    triangles, colors, owners = [], [], []
    for i, node in enumerate(nodes):
        matrix, key = scene.graph[node]
        mesh = scene.geometry[key]
        points = trimesh.transform_points(mesh.vertices, matrix)
        triangles.append(points[mesh.faces])
        # The PBR factor alone misses the vertex pigment. GLB extras retain
        # each member's weathered mean sRGB after both factors are applied.
        color = mesh.metadata["color"]
        colors.append(np.broadcast_to(color, (len(mesh.faces), 3)))
        owners.extend([i] * len(mesh.faces))
    tri = np.concatenate(triangles)
    faults = list(blocked(tri, route()))
    assert not faults, faults[:4]
    counts = Counter(n.split(".")[1] for n in nodes)
    assert counts["closure"] == 45 and counts["corbel"] == 720
    report = {"members": len(nodes), "faces": len(tri), "roles": counts,
              "samples": len(list(route())), "blocked": len(faults)}
    print(path, report, flush=True)
    return tri, np.concatenate(colors), np.array(owners), report


def ink(depth, ids, colors, owners, scale):
    """Shade recesses and distinguish bed joints from triangle diagonals."""
    visible = ids >= 0
    d = np.where(visible, depth, -1e4)
    stones = owners[ids]
    tone = np.ones_like(d)
    for axis in (0, 1):
        tone -= .12 * (np.roll(stones, 1, axis) != stones)
        for shift in (-8, -2, 2, 8):
            gap = np.roll(d, shift, axis) - d
            tone -= .075 * np.clip(gap / scale, 0, 1)
    rgb = colors[ids] * tone[:, :, None]
    rgb[~visible] = PAPER
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def project(tri, colors, owners, eye, center, span=None):
    """Orthographic drawing or, with no span, a human viewpoint in the actual void."""
    normals = trimesh.triangles.normals(tri)[0]
    eye = np.asarray(eye, float)
    if span:
        eye = trimesh.unitize(eye)
        front = normals @ eye > 1e-7
        light = trimesh.unitize([-.55, .83, -.48])
        value = .49 + .68 * np.maximum(0, normals[front] @ light)
        # Darken the recessed gallery surfaces behind the five open portals.
        if eye[2] < 0:
            x, y, z = tri[front].mean(1).T
            sheltered = (abs(x) <= 11) & (y >= 18.49) & (y < 24.4) & (z < 5.9)
            value[sheltered] *= 1 - .55*np.clip((z[sheltered]+6.2)/4, 0, 1)
        right = trimesh.unitize(np.cross([0, 1, 0], eye))
        basis = np.column_stack((right, np.cross(right, eye), eye))
        points = (tri[front]-center) @ basis * (W/span) + [W/2, H/2, 0]
        depth, ids = projection.raster(points, W, H)
        scale = W/span * .55
    else:
        rays = eye - tri.mean(axis=1)
        front = np.einsum("ij,ij->i", normals, rays) > 1e-7
        distance = np.linalg.norm(rays[front], axis=1)
        lamp = trimesh.unitize(rays[front] + [0, 1.5, -1])
        value = (.66 + .56*np.maximum(0, (normals[front]*lamp).sum(1))) / (1 + .039*distance)
        depth, ids = projection.perspective(tri[front], eye, center, W, H, hfov=94, near=.12)
        depth, scale = -depth, .6
    return ink(depth, ids, colors[front]*value[:, None], owners[front], scale)


def section(tri, colors, owners, plane, center, span):
    """Saw at constant X. Ink the convex cut polygon of each stone, not its AABB."""
    near = tri[:, :, 0].min(1)
    far = tri[:, :, 0].max(1)
    keep = far > plane
    part, source = projection._clip_near(tri[keep][:, :, [2, 1, 0]], plane)
    im = project(part[:, :, [2, 1, 0]], colors[keep][source], owners[keep][source],
                 [-1, 0, 0], center, span)
    draw = ImageDraw.Draw(im)
    cut = (near < plane) & (far > plane)
    # Fetch all triangles of a cut member, including those meeting the plane on an edge.
    for stone in np.unique(owners[cut]):
        start, end = owners.searchsorted([stone, stone+1])
        faces = tri[start:end] - [plane, 0, 0]
        points, _, _ = projection._section_points(faces, -100)
        outline = convex_outline((W/2+(z-center[2])*W/span, H/2-(y-center[1])*W/span)
                                 for _, y, z in points)
        if len(outline) >= 3:
            draw.polygon(outline, fill=(87, 53, 44), outline=(125, 78, 58))
    return im


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{STEM}.glb"
    expected = None
    if "--reload" not in sys.argv:
        result = build()
        assert result.quality.status == "pass"
        expected = {p.id for p in result.document.placements}
        export_mesh_artifact(result.scene, path)
        del result
    tri, colors, owners, report = reload_mesh(path, expected)
    sheet = Image.new("RGB", (1800, 2560), "#232527")
    report["plates"] = {}
    for i, (name, title, eye, center, span, limits) in enumerate([
        ("exterior", "NINE LIFTS   /   72 RISERS", [.49,.39,-1], [0,8,0], 94, None),
        ("shrine", "FIVE DOORS   /   OPEN CREST", [-.23,.15,-1], [0,23,0], 32, None),
        ("interior", "PORTICO   /   LOOKING ALONG THE VAULT", [-9,20.1,-2.6], [0,22,-2.6], None,
         ([-12.3,18,-6.8], [12.3,25,1.2])),
        ("galleries", "TWIN CORBELS   /   CENTRAL SPINE", -4.7, [0,23.5,.4], 19, None),
        ("upper", "FIRST FLIGHT   /   TOWARDS THE FORECOURT", -1.51, [0,15,-3], 48, None),
        ("section", "RETURN FLIGHT   /   INTO THE TOMB", 1.51, [0,15,-3], 48, None),
        ("turn", "HALF-LANDING   /   STAIR AND RETURN", [0,11.1,-8.4], [0,11.1,-5], None,
         ([-3,8,-9], [3,16,4.5])),
        ("crypt", "BURIAL CHAMBER   /   INLAID LID", [1.5,2.35,5.6], [1.5,2.85,10], None,
         ([-1.5,0,5], [4.5,7,14])),
    ]):
        if isinstance(eye, float):
            im = section(tri, colors, owners, eye, center, span)
        else:
            use = slice(None)
            if limits:
                use = ((tri.max(1) > limits[0]) & (tri.min(1) < limits[1])).all(1)
            im = project(tri[use], colors[use], owners[use], eye, center, span)
        dest = OUT / f"{STEM}-{name}.png"
        im.save(dest)
        with Image.open(dest) as saved:
            saved.verify()
        if name in ("shrine", "crypt"):
            r, g, b = np.asarray(im, dtype=float).transpose(2, 0, 1)
            assert (g > r*1.2).sum() > 500 and (r > g*1.4).sum() > 500, "lost plaster colors"
        report["plates"][name] = im.size
        print(dest, flush=True)
        x, y = 900*(i % 2), 640*(i//2)
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+610), f"PALENQUE     /     {i+1:02}     {title}",
                                   font_size=17, fill=PAPER)
    sheet.save(OUT / f"{STEM}.png")
    sheet.resize((900, 1280), Image.Resampling.LANCZOS).save(OUT / f"{STEM}-preview.png")
    (OUT / f"{STEM}-reload.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
