"""OPENBLAS_NUM_THREADS=1 python -m scripts.sacre_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture import BuildRequest, build
from core.architecture.sacre import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'sacre.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'sacre':True})
    z = -23.648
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
        ('exterior', [.65,.5,-1], [19,20,-10], 131, None),
        ('ascent', [.58,.43,-1], [41,20,z], 85, None),
        ('interior', [1,.11,-.32], [26,21,z], 32, None),
        ('section', [0,0,-1], [38,21,z], 71, (2,z)),
        ('market', [1,.26,-.45], [54,5,z], 37, None),
        ('canopy', [.44,.3,-1], [26,33,z], 36, None),
        ('tribune', [.24,.15,-1], [26,19,z+9], 19, None),
        ('viaduct', [.25,.2,-1], [45,7,z], 32, None),
    ]):
        limits = [[], [(0,1,17)], [(0,1,19),(0,-1,31.6)], [(0,1,8)],
                  [(0,1,44)], [(0,1,18),(1,1,21)],
                  [(0,1,19),(0,-1,33),(2,1,z+5),(1,-1,25)],
                  [(0,1,31),(2,1,z-3.3),(2,-1,z+3.3)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'sacre-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LE SACRE    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "sacre-preview.png")
    sheet.save(OUT / 'sacre.png')


if __name__ == '__main__':
    main()
