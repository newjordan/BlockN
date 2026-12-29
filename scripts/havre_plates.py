"""OPENBLAS_NUM_THREADS=1 python -m scripts.havre_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture import BuildRequest, build
from core.architecture.havre import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'havre.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'havre':True})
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
        if name == "slips":
            mask &= ~((tri[:,:,1].min(1)>-8.101) & (tri[:,:,1].max(1)<-7.939))
        if name == "gate":
            mask &= (tri[:,:,2].min(1)<57.999) | (tri[:,:,1].min(1)>.44)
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
        ('exterior', [.94,.54,.68], [0,13,42], 163, None),
        ('quay', [.38,.41,1], [0,3,76], 87, None),
        ('interior', [.12,.18,1], [0,7,51], 24, None),
        ('section', [-1,0,0], [0,9,70], 101, (0,.04)),
        ('wheel', [-1,.19,.36], [4,6,54], 12, None),
        ('tracery', [.24,.16,1], [0,4,54], 9, None),
        ('slips', [-.48,.5,1], [0,-6,100], 51, None),
        ('gate', [.6,.28,1], [0,5,48], 48, None),
    ]):
        limits = [[], [], [(2,-1,57.4),(2,1,34)], [(2,1,25)],
                  [(0,1,2),(0,-1,5.7),(2,1,49),(2,-1,58),(1,-1,10)],
                  [(2,-1,56),(2,1,52)],
                  [(2,1,85)],
                  [(2,-1,58.5),(2,1,33)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'havre-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   HAVRE DES IMAGIERS    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "havre-preview.png")
    sheet.save(OUT / 'havre.png')


if __name__ == '__main__':
    main()
