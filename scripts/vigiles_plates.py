"""OPENBLAS_NUM_THREADS=1 python -m scripts.vigiles_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
from core.architecture import projection

from core.architecture import BuildRequest, build
from core.architecture.vigiles import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'vigiles.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'vigiles':True})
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
        ('exterior', [.94,.54,.68], [0,14,42], 174, None),
        ('close', [.7,.48,-1], [0,13,72], 116, None),
        ('interior', [.16,.17,-1], [0,1,98], 27, None),
        ('section', [-1,0,0], [0,12,71], 99, (0,.04)),
        ('coffers', [-1,.23,.42], [3,0,72], 21, None),
        ('crown', [.24,.16,1], [0,28,98], 60, None),
        ('garth', [-.58,.64,1], [0,0,49], 43, None),
        ('tombs', [.3,1,.4], [0,-4,98], 41, None),
    ]):
        limits = [[], [(2,1,33)], [(2,1,92),(1,-1,12)], [(2,1,25)],
                  [(0,1,0),(2,1,64),(2,-1,80),(1,-1,6)],
                  [(2,1,86)], [(2,1,34),(2,-1,61.45)],
                  [(2,1,85),(1,-1,-2)]][i]
        part,colors = clipped(limits) if limits else (tri,rgb)
        im = view(part, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'vigiles-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LES VIGILES    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "vigiles-preview.png")
    sheet.save(OUT / 'vigiles.png')


if __name__ == '__main__':
    main()
