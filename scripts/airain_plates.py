"""OPENBLAS_NUM_THREADS=1 python -m scripts.airain_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture import BuildRequest, build
from core.architecture.airain import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'airain.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'airain':True})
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
        ('exterior', [.55,.5,-1], [26,18,-10], 146, None),
        ('gallery', [.42,.27,-1], [52,15,z], 69, None),
        ('interior', [-1,.24,.32], [45,16,z], 33, (0,40)),
        ('section', [0,0,-1], [42,16,z], 78, (2,z)),
        ('pits', [.28,1.45,-1], [56,7,z], 31, None),
        ('crane', [.24,.15,-1], [17,18,z], 23, None),
        ('bronze', [.44,.4,-1], [67.6,5,z-6], 6, None),
        ('mould', [.24,.16,-1], [67.6,5,z+6], 6, (2,z+6)),
    ]):
        limits = [(0,1,27.5)] if i else []
        if i==3:
            limits = [(0,1,8)]
        if i==4:
            limits += [(1,-1,11),(2,1,z-8.6),(2,-1,z+8.6),(0,1,46),(0,-1,64)]
        if i==5:
            limits = [(0,1,8),(0,-1,27),(2,1,z-5),(2,-1,z+6)]
        if i>=6:
            limits = [(0,1,65.61),(0,-1,69.59),(2,1,center[2]-1.99),
                      (2,-1,center[2]+1.99),(1,-1,8),(1,1,3.2)]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'airain-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   NOTRE-DAME D AIRAIN    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "airain-preview.png")
    sheet.save(OUT / 'airain.png')


if __name__ == '__main__':
    main()
