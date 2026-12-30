"""OPENBLAS_NUM_THREADS=1 python -m scripts.thalj_plates [--reload]"""
from pathlib import Path
import sys
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.thalj import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'thalj.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"thalj": True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [str(c)[:500] for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        # Preserve individual glaze colours rather than the weathered wall default.
        tiles = {p.id:p for p in result.document.placements if 'thalj' in p.parameters or
                 'part' in p.parameters or str(p.parameters.get('opening_id')).startswith('thalj.')}
        for block in result.scene.blocks:
            p = tiles.get(block.parameters['primitive_id'])
            if p is not None:
                material = trimesh.visual.material.PBRMaterial(baseColorFactor=p.material, roughnessFactor=.48)
                block.mesh.visual = trimesh.visual.TextureVisuals(material=material)
        export_mesh_artifact(result.scene, path)
        del result
    counts = []
    tri, rgb, boxes = geometry(path, face_counts=counts)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    errors = list(faults(m, boxes))
    assert not errors, errors
    Z = origin(m)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(lanes())), 'routes clear')
    x,y,v = boxes.mean(1).repeat(counts,axis=0).T
    centers = x,y,v
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.86,1], [28,6,Z+21], 165, None),
        ('court', [.6,.68,1], [X,4,Z+33], 76, None),
        ('interior', [.15,.22,-1], [X,7,Z+48], 27, (2,Z+47.9)),
        ('section', [-1,.1,.03], [X,4,Z+32], 71, (0,X-.01)),
        ('wells', [.3,.2,-1], [X+12,4,Z+31], 34, (2,Z+30.99)),
        ('cells', [0,-1,.01], [X,10,Z+48], 22, None),
        ('spillway', [.23,.14,1], [X,4,Z+51], 44, None),
        ('ice', [.32,1,1], [X,0,Z+22], 56, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = (x>X-18.1)&(v>Z+3)
            if name in ('interior','cells','spillway'):
                keep &= v>Z+39
            if name=='cells':
                keep &= (y>m.y_f+7.55)&((x-X)**2+(v-Z-48)**2<49)
            if name=='wells':
                keep &= (x>X+7)&(v>Z+24)&(v<Z+38)
            if name=='ice':
                keep &= (abs(x-X)<7)&(v<Z+39)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'thalj-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   THALJ    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'thalj.png')
    sheet.thumbnail((840,1176))
    sheet.save(OUT / "thalj-preview.png")


if __name__ == '__main__':
    main()
