"""OPENBLAS_NUM_THREADS=1 python -m scripts.maslak_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.maslak import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'maslak.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"maslak":True})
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
        ('pans', [.48,1,.53], [132,3,Z], 72, None),
        ('interior', [-.38,.22,1], [33,10,Z], 48, None),
        ('section', [0,.1,1], [87,7,Z], 145, None),
        ('siphon', [0,.16,1], [80,.4,Z], 61, None),
        ('gate', [.58,.35,1], [107,6,Z], 56, None),
        ('knee', [-.54,.42,1], [64,-2,Z+3], 11, None),
        ('harvest', [.48,.36,1], [141,2,Z+9], 26, None),
    ]):
        keep = [slice(None),xmid>104,(xmid>22)&(xmid<44)&(z<0),
                (xmid>21)&(z<0),(xmid>56)&(xmid<104)&(z<3.1)&(z>0),
                xmid>78,(xmid>59)&(xmid<69)&(z>2)&(z<3.65),
                (xmid>125)&(z>0)&(z<18)][i]
        center[1] += 4.58
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'maslak-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   MASLAK   /   SALT MARCHES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'maslak.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "maslak-preview.png")


if __name__ == '__main__':
    main()
