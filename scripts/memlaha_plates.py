"""OPENBLAS_NUM_THREADS=1 python -m scripts.memlaha_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.memlaha import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'memlaha.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"memlaha":True})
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
    vertices = vertices[(vertices[:,0]>=44)&(vertices[:,0]<=140)&(vertices[:,1]<5)]
    points = set(map(tuple,np.rint(vertices*10000).astype(int)))
    for i in range(97):
        k,j = divmod(i,12)
        y = 1200+k*5000+625*min(j,8)
        for z in (-2,-1,0,1,2,-3.25,-2.25,2.25,3.25):
            assert ((44+i)*10000,y+(5600 if abs(z)>2 else 0),round((Z+z)*10000)) in points
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())),'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.64,.78,1], [62,16,-12], 203, None),
        ('gardens', [.35,1,.68], [92,5,Z], 117, None),
        ('interior', [-.38,.23,1], [33,10,Z], 40, None),
        ('section', [0,.06,1], [58,8,Z], 80, None),
        ('sluice', [.55,.85,1], [66,3,Z-4], 16, None),
        ('arches', [.91,.24,.38], [137,7,Z], 71, None),
        ('quay', [.7,.68,1], [33,7,Z+10], 55, None),
        ('grade', [1,.24,.31], [69,5,Z], 28, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        keep = [slice(None),(lo>=44)&(hi<=140), (lo>=22)&(hi<=44)&(z<0),
                (lo>=22)&(hi<=100)&(z<0),(lo>=58)&(hi<=73)&(z<0),
                (lo>=130),(lo>=22)&(hi<=44),(lo>=50)&(hi<=80)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'memlaha-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   MEMLAHA   /   SALT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'memlaha.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "memlaha-preview.png")


if __name__ == '__main__':
    main()
