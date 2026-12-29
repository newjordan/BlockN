"""OPENBLAS_NUM_THREADS=1 python -m scripts.fener_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.fener import ascent_faults, faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'fener.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"fener":True})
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
    assert not (issues := list(ascent_faults(tri))), issues[:6]
    print('918 clear ascent rays')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.56,.58,-1], [48,23,-14], 202, None),
        ('harbour', [1,.55,.62], [69,27,Z], 120, None),
        ('interior', [-.43,.42,-1], [40,8,Z], 47, (2,Z-3)),
        ('section', [-1,.04,0], [70,32,Z], 106, (0,70)),
        ('drive', [1,1,-.53], [70,2,Z], 16, None),
        ('lantern', [-.45,.58,-1], [70,51,Z], 32, (2,Z-4)),
        ('ascent', [-.4,.38,-1], [70,23,Z], 35, (2,Z-1)),
        ('leat', [-.46,.54,-1], [111,3,Z], 75, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        y = tri[:,:,1].mean(1)
        keep = [slice(None),lo>21,(lo>21)&(hi<59), (lo>59)&(hi<81),
                (lo>65)&(hi<76)&(abs(z)<4.4)&(y<4.5), (lo>58)&(y>47)&(y<56),
                (lo>59)&(hi<81)&(y>15)&(y<31),lo>79.9][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'fener-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   FENER   /   BEACON    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'fener.png')


if __name__ == '__main__':
    main()
