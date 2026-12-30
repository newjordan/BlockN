"""OPENBLAS_NUM_THREADS=1 python -m scripts.great_zimbabwe_conical_plates [--reload]"""
from collections import Counter
import json
from math import dist
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection
from core.architecture.great_zimbabwe_conical import (
    GRADE, LANE, PASSAGE, build, frame, plan, point, soundings, route,
)
from core.architecture.io import export_mesh_artifact
from core.architecture.stone_routes import blocked

OUT = Path("build/apprenticeship/stone-monuments-showcase")
STEM = "great_zimbabwe_conical"
W, H = 1800, 1200
PAPER = (248, 237, 215)


def reload_mesh(path, expected):
    scene = trimesh.load_scene(path, process=False)
    nodes = scene.graph.nodes_geometry
    if expected is not None:
        assert set(nodes) == expected
    faces, colors, roles, owners = [], [], [], []
    for i, node in enumerate(nodes):
        matrix, key = scene.graph[node]
        mesh = scene.geometry[key]
        faces.append(trimesh.transform_points(mesh.vertices, matrix)[mesh.faces])
        colors.append(mesh.metadata["color"])
        roles.append(node.split(".")[1])
        owners.extend([i]*len(mesh.faces))
    tri = np.concatenate(faces)
    counts = Counter(roles)
    assert counts["kernel"] == 51 and counts["chevron"] == 200 and counts["step"] == 42
    samples = list(route())
    faults = list(blocked(tri, samples))
    assert not faults, faults[:3]
    # Measure clear air between the actual reloaded faces, not between placement bounds.
    widths = []
    for i in range(10, 127, 4):
        row = []
        for hits in soundings(tri, i+.41, [GRADE+.12, GRADE+5.92]):
            outer, inner = hits[hits < 5.5], hits[hits > 5.5]
            for side in (outer, inner):
                assert np.allclose(side[1:-1:2], side[2::2], atol=1e-5), (i, side)
            row.append(inner[0]-outer[-1])
        widths.append(row)
    minima = np.min(widths, axis=0)
    assert np.allclose(minima, [1.537, 2.338], atol=.003)
    report = {"members": len(nodes), "triangles": len(tri), "roles": counts,
              "samples": len(samples), "blocked": len(faults), "cross_sections": len(widths),
              "min_clear_m_at_0.12_and_5.92": minima.round(4).tolist(),
              "passage_centerline_m": round(sum(dist(plan(i, LANE), plan(i+1, LANE))
                                               for i in range(*PASSAGE)), 3)}
    print(report, flush=True)
    return tri, np.asarray(owners), np.asarray(colors), np.asarray(roles), report


def axes(direction):
    out = trimesh.unitize(direction)
    up = [0, 0, -1] if abs(out[1]) > .999 else [0, 1, 0]
    right = trimesh.unitize(np.cross(up, out))
    return np.column_stack([right, np.cross(out, right), out])


def exposed(tri):
    """Elide coincident paired triangles only after surveying all members."""
    # Sort XYZ triples as records, never independently down the three columns.
    points = np.ascontiguousarray(tri, dtype=np.float32).view("V12").reshape(-1, 3)
    keys = np.sort(points, axis=1).view("V36").ravel()
    _, index, counts = np.unique(keys, return_index=True, return_counts=True)
    return np.sort(index[counts == 1])


class Plates:
    def __init__(self, tri, owners, colors, roles):
        self.all, self.members = tri, owners
        self.roles, self.colors = roles, colors
        visible = exposed(tri)
        self.tri = tri[visible]
        self.owners = owners[visible]
        self.normals, valid = trimesh.triangles.normals(self.tri)
        assert valid.all()
        self.sun = axes([.54, 1, .33])
        lit = self.normals @ self.sun[:, 2] > 0
        points = self.tri[lit] @ self.sun * 26 + [1350, 1350, 0]
        self.shadow, _ = projection.raster(points, 2700, 2700)

    def shade(self, depth, ids, faces, basis, origin, scale, focal=None):
        """Back-project pixels into a common solar depth map, including in the slot."""
        y, x = np.nonzero(ids >= 0)
        z = depth[y, x]
        hits = faces[ids[y, x]]
        if focal:
            local = np.column_stack([(x-(W-1)/2)*z/focal, ((H-1)/2-y)*z/focal, -z])
            sky = np.linspace([93, 158, 182], PAPER, H)
        else:
            local = np.column_stack([x-W/2, H/2-y, z])/scale
            sky = np.tile(PAPER, (H, 1))
        coordinates = (local @ (basis.T @ self.sun) + origin @ self.sun)*26 + [1350, 1350, 0]
        sx, sy, sz = coordinates.T
        direct = np.zeros(len(x))
        for dx, dy in ((0,0), (1,0), (0,1), (1,1)):
            sun_z = self.shadow[sy.astype(int)+dy, sx.astype(int)+dx]
            direct += .25*(sz+2.2 >= sun_z)
        normals = self.normals[hits]
        direct *= np.clip(normals @ self.sun[:, 2], 0, .69)
        ambient = .62+.14*normals[:, 1]
        light = ambient[:, None]*[.91,.95,1.04] + direct[:, None]*[1.03,.96,.85]
        # Ink the joints between members, not the diagonals within a single block.
        owner = np.where(ids >= 0, self.owners[faces[ids]], -1)
        d = np.where(ids >= 0, -depth if focal else depth/scale, -1e3)
        tone = np.ones_like(d)
        for axis in (0, 1):
            tone -= .23*(owner != np.roll(owner, 1, axis))
            for shift in (-13, -3, 3, 13):
                tone -= .058*np.clip((np.roll(d, shift, axis)-d)*1.7, 0, 1)
        rgb = np.broadcast_to(sky[:, None], (H, W, 3)).astype(np.uint8)
        rgb[y, x] = (self.colors[self.owners[hits]]*light*tone[y, x, None]).clip(0, 255)
        return Image.fromarray(rgb)

    def view(self, eye, center, span=None):
        center = np.asarray(center)
        if span:
            basis = axes(eye)
            scale = W/span
            faces = np.flatnonzero(self.normals @ basis[:, 2] > 1e-7)
            points = (self.tri[faces]-center) @ basis * [scale, -scale, scale] + [W/2, H/2, 0]
            depth, ids = projection.raster(points, W, H)
            return self.shade(depth, ids, faces, basis, center, scale)
        eye = np.asarray(eye)
        basis = axes(eye-center)
        front = np.einsum("ij,ij->i", self.normals, eye-self.tri[:, 0]) > 1e-7
        faces = np.flatnonzero(front)
        depth, ids = projection.perspective(self.tri[faces], eye, center, W, H, near=.14, hfov=96)
        return self.shade(depth, ids, faces, basis, eye, 1, .5*W/np.tan(np.deg2rad(48)))

    def section(self, station, offset, span):
        """Saw along the normal of the oval. Poché comes from the cut edges, not hulls."""
        _, _, nx, nz = frame(station)
        basis = axes([-nz, 0, nx])
        center = point(station, offset, 5.98)
        scale = W/span
        points = (self.all-center) @ basis * [scale, -scale, -scale] + [W/2, H/2, 0]
        low, high = points.min(1), points.max(1)
        keep = (high[:, 2] > 0) & (low[:, 2] < 16*scale) & (low[:, 0] < W) & (high[:, 0] > 0)
        part, source = projection._clip_near(points[keep], 0)
        part[:, :, 2] *= -1
        depth, ids = projection.raster(part, W, H)
        far = np.clip(-depth/scale/16, 0, 1)
        pigment = self.colors[self.members[keep][source[ids]]]
        rgb = pigment*(.78-.75*far[:, :, None]) + PAPER*np.minimum(1, far[:, :, None]+.08)
        rgb[ids < 0] = PAPER
        image = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        cut = keep & (low[:, 2] < 0)
        t = points[cut]
        u = np.roll(t, 1, axis=1)
        edge = (t[:, :, 2] < 0) != (u[:, :, 2] < 0)
        a, b = t[edge], u[edge]
        ends = (a - (b-a)*a[:, 2:]/(b-a)[:, 2:])[:, :2].reshape(-1, 2, 2)
        # Even/odd scan conversion per stone also works for a concave disk sector.
        pieces = self.members[cut]
        for stone in np.unique(pieces):
            start, stop = pieces.searchsorted([stone, stone+1])
            segments = ends[start:stop]
            rows = {}
            for (x0, y0), (x1, y1) in segments:
                for y in range(int(np.ceil(min(y0, y1))), int(np.ceil(max(y0, y1)))):
                    rows.setdefault(y, []).append(x0+(y-y0)*(x1-x0)/(y1-y0))
            fill = {"packing": "#98583c", "kernel": "#98583c", "chevron": "#c58639",
                    "earth": "#714029", "path": "#714029"}.get(self.roles[stone], "#342b30")
            for y, xs in rows.items():
                xs.sort()
                for left, right in zip(xs[::2], xs[1::2]):
                    draw.line((left, y, right, y), fill)
            for segment in segments:
                draw.line(tuple(segment.ravel()), "#c0986f")
        return image


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{STEM}.glb"
    expected = None
    if "--reload" not in sys.argv:
        result = build()
        assert result.quality.status == "pass", [c for c in result.quality.checks if c.status != "pass"]
        expected = {p.id for p in result.document.placements}
        export_mesh_artifact(result.scene, path)
        del result
    tri, owners, colors, roles, report = reload_mesh(path, expected)
    plates = Plates(tri, owners, colors, roles)
    views = [
        ("exterior", "GREAT ENCLOSURE   /   HIGH WALL", ([.56,.72,1], [0,3,0], 114)),
        ("plan", "SEVEN DAGA COURTS   /   THREE GATES", ([0,1,0], [0,0,0], 126)),
        ("gate", "ROUNDED RETURNS   /   STEPPED SADDLE", (point(0,-3.35,2.02), point(0,3,2.55))),
        ("interior", "PARALLEL PASSAGE   /   NORTH TO SOUTH", (point(33,LANE,2.02), point(44,LANE,3.05))),
        ("tower", "CONICAL TOWER   /   AT THE TURN", ([29.0,1.98,21.67], [20,5.2,21.62])),
        ("chevrons", "DOUBLE CHEVRON   /   QUARTZ-TONED GRANITE", ([1,-.09,.48], point(98,1,9), 14.8)),
        ("passage", "CROSS SECTION   /   THE SLOT OPENS TO THE SKY", (87.41, 5.4, 22)),
        ("section", "TOWER COURT   /   SOLID HEART IN SECTION", (143.17, 10.25, 23)),
    ]
    sheet = Image.new("RGB", (W, 2560), "#27222a")
    report["plates"] = {}
    for i, (name, title, args) in enumerate(views):
        im = plates.section(*args) if name in ("passage", "section") else plates.view(*args)
        dest = OUT / f"{STEM}-{name}.png"
        if name in ("passage", "section"):
            # The earth cut must run under, not over, the masonry.
            earth = np.all(np.asarray(im) == (113, 64, 41), axis=2)
            assert earth[H*3//4:].sum() > 1000 and not earth[:H//2].any()
        im.save(dest)
        with Image.open(dest) as saved:
            saved.verify()
        report["plates"][name] = im.size
        print(dest, flush=True)
        x, y = 900*(i%2), 640*(i//2)
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+610), f"GREAT ZIMBABWE    /    {i+1:02}    {title}",
                                   font_size=17, fill=PAPER)
    sheet.save(OUT / f"{STEM}.png")
    sheet.resize((900, 1280), Image.Resampling.LANCZOS).save(OUT / f"{STEM}-preview.png")
    (OUT / f"{STEM}-reload.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
