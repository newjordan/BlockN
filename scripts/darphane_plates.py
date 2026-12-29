"""OPENBLAS_NUM_THREADS=1 python -m scripts.darphane_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.darphane import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'darphane.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"darphane":True})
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
        ('exterior', [.48,.64,1], [48,14,-17], 190, None),
        ('gate', [.19,.32,1], [106,7,Z], 48, None),
        ('interior', [-.28,.23,1], [37,13,Z], 56, None),
        ('section', [0,.07,1], [71,12,Z], 112, None),
        ('stair', [-.67,.79,1], [70,9,Z], 58, None),
        ('race', [.22,.45,1], [69,3,Z+8], 58, None),
        ('engine', [-.66,.54,1], [42,2.6,Z-6], 15, None),
        ('dies', [.28,.32,1], [41,2,Z-5], 9, None),
    ]):
        keep = [slice(None),xmid>92,(xmid>21)&(xmid<53)&(z<0),
                (xmid>21)&(z<0)&((xmid<53)|(z>-5)),(xmid>51)&(xmid<94)&(z<6),
                (xmid>45)&(xmid<94)&(ymid<11)&(z>6)&(z<10),
                (xmid>36)&(xmid<48)&(z<0)&(ymid<10),
                (xmid>36)&(xmid<46)&(z<-2)&(z>-7)&(ymid<10)][i]
        center[1] += 4.58
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'darphane-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   DARPHANE   /   IMPERIAL MINT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'darphane.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "darphane-preview.png")


if __name__ == '__main__':
    main()
