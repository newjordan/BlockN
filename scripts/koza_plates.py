"""OPENBLAS_NUM_THREADS=1 python -m scripts.koza_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.koza import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'koza.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"koza":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    # Inspect both edges of each sloping flag after node transforms.
    import numpy as np
    vertices = tri.reshape(-1,3)
    vertices = vertices[(vertices[:,0]>=22)&(vertices[:,0]<=142)&(vertices[:,1]<6.13)]
    points = set(map(tuple,np.rint(vertices*1000).astype(int)))
    for i in range(49):
        for x in (22+i,142-i):
            for j in range(-3,4):
                assert (x*1000,120+125*i,round((Z+j)*1000)) in points
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())),'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.84,.75,1], [81,18,-15], 246, None),
        ('court', [.85,1,.58], [160,4,Z], 58, None),
        ('interior', [-.36,.28,1], [188,11,Z], 40, None),
        ('section', [0,.05,1], [170,9,Z], 66, None),
        ('scales', [.52,.3,1], [188,3,Z-4.5], 13, None),
        ('silk', [.37,.24,1], [157,3,Z-8], 24, None),
        ('cistern', [.37,.48,1], [82,6,Z], 42, None),
        ('grade', [0,.25,1], [82,6,Z], 126, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        keep = [slice(None),(lo>=140)&(hi<=178), (lo>=178)&(z<0),(lo>=140)&(z<0),(lo>=183)&(hi<=193)&(z>-7)&(z<0),
                (lo>=142)&(hi<=178)&(z<0), (lo>=60)&(hi<=104), (lo>=21)&(hi<=142)&(z<0)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'koza-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   KOZA HAN   /   SILK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'koza.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "koza-preview.png")


if __name__ == '__main__':
    main()
