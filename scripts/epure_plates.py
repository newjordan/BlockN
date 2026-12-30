"""OPENBLAS_NUM_THREADS=1 python -m scripts.epure_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture import BuildRequest, build
from core.architecture.epure import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'epure.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'epure':True})
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path, inks={'pier_capital':(225,150,62), 'vault_boss':(148,71,29),
        'vault_rib':(244,218,169), 'ridge':(94,66,45), 'glazing':(66,114,144),
        'floor':(194,171,138), 'vault_web':(158,124,94)})
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    def clipped(limits):
        # Slice the actual faces at every boundary, including the back of the detail.
        mask = np.ones(len(tri),bool)
        for axis,sign,value in limits:
            mask &= (tri[:,:,axis]*sign).max(1)>=sign*value
        part, colors = tri[mask], rgb[mask]
        for axis,sign,value in limits:
            order = [0,1,2]
            order[axis],order[2] = order[2],order[axis]
            rotated = part[:,:,order]
            rotated[:,:,2] *= sign
            rotated, ids = projection._clip_near(rotated,value*sign)
            rotated[:,:,2] *= sign
            part, colors = rotated[:,:,order], colors[ids]
        return part,colors

    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.51,.55,-1], [-23,17,3], 115, None),
        ('quarry', [-.7,.75,-1], [-43,16,6], 81, None),
        ('interior', [-.33,.36,-1], [-28,19,9], 39, None),
        ('section', [0,0,-1], [-43,14,6], 64, None),
        ('wagon', [.47,.68,-1], [-50,7,4], 9, None),
        ('tracing', [.1,1,-.22], [-28,11,6], 16, None),
        ('school', [.2,.16,-1], [-28,18,14], 26, None),
        ('bridge', [.46,.25,-1], [-15,8,6], 30, None),
    ]):
        limits = [[], [(0,-1,-20)], [(2,1,3),(0,-1,-21),(0,1,-35)], [(2,1,5.7)],
                  [(0,1,-55),(0,-1,-45),(2,1,2.3),(2,-1,6)],
                  [(0,1,-34),(0,-1,-22),(1,-1,12),(1,1,10)],
                  [(2,1,10),(0,1,-35),(0,-1,-21),(1,1,10)],
                  [(0,1,-23),(0,-1,-5),(2,1,3),(1,-1,17)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'epure-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LA GRANDE EPURE    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "epure-preview.png")
    sheet.save(OUT / 'epure.png')


if __name__ == '__main__':
    main()
