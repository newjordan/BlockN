"""OPENBLAS_NUM_THREADS=1 python -m scripts.zincir_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.zincir import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'zincir.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"zincir":True})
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
        ('exterior', [.48,.64,1], [47,14,-17], 184, None),
        ('gate', [.22,.41,1], [81,7,Z], 89, None),
        ('interior', [-.32,.23,1], [33,9,Z], 44, None),
        ('section', [0,.08,1], [72,10,Z], 108, None),
        ('boom', [.16,.24,1], [81,1,Z+10], 41, None),
        ('docks', [.42,.66,1], [57,2,Z+10], 33, None),
        ('links', [-.26,.38,1], [81,0,Z+10], 6, None),
        ('forge', [.48,.36,1], [33,3,Z-6], 20, None),
    ]):
        keep = [slice(None),xmid>45,(xmid>21)&(xmid<45)&(z<0),
                (xmid>21)&(z<0),(xmid>59)&(xmid<103)&(z>7)&(z<12),
                (xmid>45)&(xmid<69)&(z>2),(xmid>76)&(xmid<86)&(z>9)&(z<11),
                (xmid>23)&(xmid<43)&(z<0)&(ymid<13)][i]
        center[1] += 4.58
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'zincir-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   ZINCIR   /   SEA GATE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'zincir.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "zincir-preview.png")


if __name__ == '__main__':
    main()
