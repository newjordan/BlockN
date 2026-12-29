"""OPENBLAS_NUM_THREADS=1 python -m scripts.saah_plates [--reload]"""
from pathlib import Path
import sys
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.saah import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'saah.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"saah": True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [str(c)[:500] for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        # Preserve individual glaze colours rather than the weathered wall default.
        tiles = {p.id:p for p in result.document.placements if 'saah' in p.parameters or
                 'part' in p.parameters or str(p.parameters.get('opening_id')).startswith('saah.')}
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
        ('courts', [.54,.72,1], [X+14,10,Z+35], 91, None),
        ('interior', [.16,.35,-1], [X+14,9,Z+56], 36, (2,Z+55)),
        ('section', [-1,.09,.02], [X+14,10,Z+33], 76, (0,X+13.98)),
        ('hours', [.18,.26,1], [X+14,13,Z+16], 59, None),
        ('star', [0,-1,.01], [X+14,15,Z+56], 30, None),
        ('division', [.3,.78,-1], [X+14,4,Z+10], 40, None),
        ('oranges', [-.85,.94,.45], [X+28,0,Z+28], 39, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = (x>X-6.1)&(v>Z+3)
            if name=='interior':
                keep &= v>Z+45
            if name=='hours':
                keep &= (v<Z+20)&(v>Z+12)&(abs(x-X-14)<5)
            if name=='division':
                keep &= (v<Z+14)&(y<m.y_f+6.2)
            if name=='oranges':
                keep &= (x>X+21.9)&(v>Z+11.9)&(v<Z+45)
            if name=='star':
                keep &= (y>m.y_f+12.39)&((x-X-14)**2+(v-Z-56)**2<81)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'saah-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   SAAH    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'saah.png')


if __name__ == '__main__':
    main()
