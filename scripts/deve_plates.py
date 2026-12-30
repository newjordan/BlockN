"""OPENBLAS_NUM_THREADS=1 python -m scripts.deve_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.deve import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'deve.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"deve":True})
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
        ('exterior', [.54,.76,1], [40,12,-15], 190, None),
        ('kemer', [.93,.22,.46], [49,10,Z], 112, None),
        ('interior', [-.24,.36,1], [81,13,Z], 56, None),
        ('section', [0,.08,1], [64,11,Z], 100, None),
        ('tanks', [-.54,.85,1], [40,9,Z], 45, None),
        ('spokes', [.05,1,.04], [81,4,Z], 88, None),
        ('barrel', [-1,.16,.23], [34,4,Z], 24, None),
        ('trough', [.36,.6,1], [81,2,Z+22.5], 17, None),
    ]):
        keep = [slice(None),(xmid>22)&(xmid<55),(xmid>63)&(xmid<99)&(z<0)&(z>-17),
                (xmid>21)&(z<0)&(z>-17),(xmid>24)&(xmid<55)&(abs(z)<9),
                (xmid>55)&(ymid<13),(xmid>24)&(xmid<44)&(z<2),
                (xmid>75)&(xmid<87)&(z>16)&(z<24)&(ymid<13)][i]
        center[1] += 4.58
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'deve-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   DEVE HAN   /   CARAVAN MARKET    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'deve.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "deve-preview.png")


if __name__ == '__main__':
    main()
