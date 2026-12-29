"""OPENBLAS_NUM_THREADS=1 python -m scripts.carriere_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.carriere import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'carriere.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'carriere':True})
    z = -23.648
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.42,.45,-1], [38,18,-10], 162, None),
        ('arcade', [.38,.25,-1], [66,15,z], 83, None),
        ('interior', [-1,.2,.29], [49,21,z], 37, (0,43)),
        ('section', [0,0,-1], [53,16,z], 96, (2,z)),
        ('descent', [.48,.55,-1], [78,9,z], 47, (2,z-2)),
        ('road', [.35,.24,-1], [24,13,z], 42, None),
        ('tracing', [.2,1,-.3], [45,14,z-6], 11, None),
        ('carriage', [.42,.24,-1], [25,20,z], 14, None),
    ]):
        keep = mid[:,0]>35 if i else slice(None)
        if i==3:
            keep = mid[:,0]>8
        if i==4:
            keep &= (mid[:,0]>60)&(mid[:,1]<20)&(mid[:,2]>z-4)
        if i in (5,7):
            keep = (mid[:,0]>11)&(mid[:,0]<35)&(abs(mid[:,2]-z)<3.4)
        if i==6:
            keep &= (mid[:,1]<15)&(abs(mid[:,2]-z+6)<2.65)&(abs(mid[:,0]-45)<2.55)
        if i==7:
            keep &= (abs(mid[:,0]-25)<3)&(abs(mid[:,2]-z)<1.6)&(mid[:,1]>16)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'carriere-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LA CARRIERE    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "carriere-preview.png")
    sheet.save(OUT / 'carriere.png')


if __name__ == '__main__':
    main()
