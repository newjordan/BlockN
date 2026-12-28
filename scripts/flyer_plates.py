"""python -m scripts.flyer_plates [--reload]"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view, clear_nave


def compare(names=("orders", "flyers"), title="flyers"):
    sheet = Image.new('RGB', (1600, 1980), '#262932')
    station = -20.352 + 3*3.3792
    for col, name in enumerate(names):
        tri, rgb, boxes = geometry(OUT / f'{name}.glb')
        assert clear_nave(boxes)
        print(name, len(boxes), 'members', len(tri), 'faces')
        mid = tri.mean(axis=1)
        for row, (label, mask, eye, center, span) in enumerate([
            ('exterior', np.ones(len(mid), bool), [.95,.37,-.54], [0,21,0], 83),
            ('vault', (mid[:,1]<21.5) & (mid[:,2]>-15) & (mid[:,2]<0),
             [.31,.79,-.69], [0,11,-8], 31),
            ('section', abs(mid[:,2]-station)<1.55, [0,0,-1], [0,11,station], 30),
        ]):
            im = view(tri[mask], rgb[mask], eye, center, span, (1280, 992))
            im.save(OUT / f'{name}-flyer-{label}.png')
            x, y = 800*col, 660*row
            sheet.paste(im.resize((800,620), Image.Resampling.LANCZOS), (x,y))
            ImageDraw.Draw(sheet).text((x+16,y+628), f'{name.upper()}   /   {label.upper()}',
                                       fill='white', font_size=18)
    sheet.save(OUT / f"{title}.png")
    sheet.resize((800,990)).save(OUT / f"{title}-review.png")


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', seed=41))
        assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status=='fail']
        export_mesh_artifact(result.scene, OUT / 'flyers.glb')
    compare()
