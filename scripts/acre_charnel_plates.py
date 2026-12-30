"""OPENBLAS_NUM_THREADS=1 python -m scripts.acre_charnel_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture.acre_charnel import build, faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'acre_charnel.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build()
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
        ('exterior', [.6,.45,1], [0,22,0], 96, None),
        ('descent', [-.4,1,.6], [0,9,0], 70, None),
        ('interior', [-.32,.24,-1], [0,12,2], 42, None),
        ('section', [0,0,-1], [0,25,0], 83, None),
        ('crypt', [.05,1,-.12], [0,1,0], 66, None),
        ('ossuary', [.46,.2,-1], [3,4,10], 18, None),
        ('lantern', [.4,.14,-1], [0,37,0], 43, None),
        ('threshold', [.3,.65,1], [5,7,17], 37, None),
    ]):
        limits = [[], [(1,-1,17)], [(2,1,-1),(1,-1,25)], [(2,1,0)],
                  [(1,-1,5)], [(2,1,6.5),(1,-1,9),(2,-1,16)],
                  [(1,1,26)], [(2,1,12),(1,-1,19)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'acre_charnel-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ACRE   /   LANTERN OF THE DEAD    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "acre_charnel-preview.png")
    sheet.save(OUT / 'acre_charnel.png')


if __name__ == '__main__':
    main()
