"""OPENBLAS_NUM_THREADS=1 python -m scripts.rasat_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.rasat import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'rasat.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"rasat":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())),'clear samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.38,.58,-1], [48,15,-11], 180, None),
        ('slit', [.32,1,-.66], [50,15,Z], 70, None),
        ('interior', [-.46,.6,-1], [50,10,Z], 48, (2,Z-8.6)),
        ('section', [-1,.11,.06], [50,16,Z], 54, (0,50)),
        ('cascade', [-.66,.7,-1], [79,9,Z], 43, None),
        ('aqueduct', [.15,.26,-1], [110,8,Z], 54, None),
    ]):
        tower = (lo>=33.99)&(hi<=66.01)
        keep = [slice(None),tower,tower&(tri[:,:,1].max(1)<19.01),
                tower,(lo>=65.99)&(hi<=90.01),lo>=89.99][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'rasat-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   RASAT   /   MERIDIAN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'rasat.png')


if __name__ == '__main__':
    main()
