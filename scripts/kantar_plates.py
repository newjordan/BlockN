"""OPENBLAS_NUM_THREADS=1 python -m scripts.kantar_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.kantar import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kantar.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"kantar":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    counts = []
    tri, rgb, boxes = geometry(path, face_counts=counts)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())),'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    xmid, ymid, z = boxes.mean(1).repeat(counts, axis=0).T
    z -= Z
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.49,.84,1], [57,16,-20], 215, None),
        ('courts', [.45,1,.43], [71,4,Z], 79, None),
        ('interior', [-.38,.22,1], [33,10,Z], 48, None),
        ('section', [0,.1,1], [83,7,Z], 145, None),
        ('scales', [.47,.24,1], [37,2.7,Z-5], 11, None),
        ('aqueduct', [.4,.28,1], [122,6,Z], 74, None),
        ('porter', [.78,.38,1], [116,3,Z+7], 19, None),
        ('stalls', [.32,.2,1], [69,5,Z-7], 24, None),
    ]):
        keep = [slice(None),(xmid>44)&(xmid<98),(xmid>22)&(xmid<44)&(z<0),
                (xmid>21)&(z<0),(xmid>34)&(xmid<40)&(ymid<10)&(z<-2)&(z>-8),
                xmid>98,(xmid>109)&(xmid<123)&(z>1),(xmid>62)&(xmid<76)&(z<0)][i]
        center[1] += 4.58
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kantar-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   KANTAR   /   CARAVAN PASS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kantar.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "kantar-preview.png")


if __name__ == '__main__':
    main()
