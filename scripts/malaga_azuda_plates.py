"""OPENBLAS_NUM_THREADS=1 python -m scripts.malaga_azuda_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture.malaga_azuda import build, faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'malaga_azuda.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build()
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path, inks={'paving':(44,163,173),'dome':(41,131,124),'dome_rib':(183,79,27),
        'capital':(224,167,89),'wall':(208,163,125),'minaret_wall':(183,121,83)})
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
        ('exterior', [.56,.48,-1], [-28,10,-3], 106, None),
        ('gate', [.45,.42,-1], [0,12,-5], 70, None),
        ('interior', [.12,-1,-.25], [0,24,0], 34, None),
        ('section', [0,0,-1], [-27,13,0], 98, None),
        ('mill', [.16,.16,-1], [0,3.6,0], 13, None),
        ('cisterns', [.48,.9,-1], [-17,14,0], 33, None),
        ('arcades', [.42,.1,-1], [-46,10,0], 39, None),
        ('portal', [.1,.15,-1], [0,14,-7], 25, None),
    ]):
        limits = [[], [], [(1,1,18),(0,1,-8),(0,-1,8),(2,1,-8),(2,-1,8)], [(2,1,0)],
                  [(2,1,-2.5),(1,-1,8)], [(0,-1,-8.1),(2,1,-4),(0,1,-28)],
                  [(0,-1,-25)], [(2,1,-9),(0,1,-8),(0,-1,8)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'malaga_azuda-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'MÁLAGA   /   ANDALUSI TIDE GATE    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "malaga_azuda-preview.png")
    sheet.save(OUT / 'malaga_azuda.png')


if __name__ == '__main__':
    main()
