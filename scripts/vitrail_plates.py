"""OPENBLAS_NUM_THREADS=1 python -m scripts.vitrail_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture import BuildRequest, build
from core.architecture.vitrail import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'vitrail.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'vitrail':True})
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path, inks={'pier_capital':(225,150,62), 'vault_boss':(181,45,41),
        'vault_rib':(244,218,169), 'ridge':(94,66,45), 'glazing':(44,98,172),
        'floor':(194,171,138), 'vault_web':(158,124,94)})
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    tri[:,:,1] -= 11.0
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
        ('exterior', [.94,.54,.68], [0,14,42], 185, None),
        ('close', [.72,.5,1], [0,10,72], 116, None),
        ('interior', [.15,.13,-1], [0,9,71], 34, None),
        ('section', [-1,0,0], [0,10,69], 110, (0,.04)),
        ('hoist', [.14,.08,-1], [0,13,54], 35, None),
        ('roundels', [.42,.21,-1], [3.6,3.5,66], 12, None),
        ('lehrs', [.58,.53,-1], [0,4,101], 55, None),
        ('walk', [-.68,.47,-1], [0,14,39], 43, None),
    ]):
        limits = [[], [(2,1,25)], [(2,1,60)], [(2,1,21)],
                  [(2,1,51),(2,-1,57)], [(0,1,0),(2,1,64),(2,-1,71)],
                  [(2,1,83)], [(2,1,24),(2,-1,54),(1,-1,19)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'vitrail-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LA VERRIERE    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "vitrail-preview.png")
    sheet.save(OUT / 'vitrail.png')


if __name__ == '__main__':
    main()
