"""OPENBLAS_NUM_THREADS=1 python -m scripts.soufflet_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture import BuildRequest, build
from core.architecture.soufflet import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'soufflet.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'soufflet':True})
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
        ('exterior', [.81,.52,-1], [0,18,-12], 139, None),
        ('west', [.19,.25,-1], [0,20,-34], 102, None),
        ('interior', [.15,.12,-1], [0,16,-34], 42, None),
        ('section', [0,0,-1], [0,16,-32], 98, None),
        ('bellows', [.64,.58,-1], [12,16,-30], 16, None),
        ('pipes', [0,.03,-1], [0,20,-32], 25, None),
        ('crossing', [.16,.09,-1], [0,7,-34], 23, None),
        ('stair', [.3,.36,-1], [22,11,-35], 52, None),
    ]):
        limits = [[], [], [(2,1,-40)], [(2,1,-32.4)],
                  [(0,1,6.6),(0,-1,17.5),(2,1,-34),(2,-1,-27.5),(1,1,13)],
                  [(2,1,-34),(2,-1,-30),(1,1,12)],
                  [(2,1,-40),(1,-1,13)],
                  [(0,1,4),(2,1,-38),(1,-1,19)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'soufflet-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   SAINT-BLAISE    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "soufflet-preview.png")
    sheet.save(OUT / 'soufflet.png')


if __name__ == '__main__':
    main()
