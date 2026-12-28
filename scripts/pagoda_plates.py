"""python -m scripts.pagoda_plates [--reload]; before.glb is the original frame."""
from pathlib import Path
import sys

from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from .castle_plates import geometry, view

OUT = Path('build/apprenticeship/japanese-carpentry-showcase')


def compare(name='brackets', before='before'):
    plate = Image.new('RGB', (1200, 1340), '#272633')
    for col, model in enumerate((before, name)):
        tri, rgb, boxes = geometry(OUT / f'{model}.glb')
        print(model, len(boxes), 'members;', len(tri), 'faces')
        timber, paint, _ = geometry(OUT / f"{model}.glb", ("eave_roof", "panel", "door", "lattice"))
        low = timber.mean(axis=1)[:, 1] < 6.7
        views = [
            ('exterior', view(tri,rgb,[.55,.24,-1],[0,16,0],23,(960,1440))),
            ('section', view(tri,rgb,[-1,0,0],[0,16,0],23,(960,1440),(0,0))),
            ('interior', view(timber[low],paint[low],[.47,.42,-1],[0,3.5,0],18,(1440,840),(2,-2))),
            ('bracket', view(timber[low],paint[low],[-1,-.32,-.36],[1.1,4.38,-4.6],5,(1440,840),(0,-.1))),
        ]
        for row,(label,im) in enumerate(views):
            im.save(OUT / f'{model}-{label}.png')
            x = col*600 + (row*300 if row<2 else 0)
            y = [0,0,510,930][row]
            target = (300,450) if row<2 else (600,350)
            plate.paste(im.resize(target,Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(plate).text((x+12,y+target[1]+12),f'{model} / {label}',font_size=18)
    plate.save(OUT/f'{name}.png')


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='japanese-pagoda',detail='standard',seed=41,variant='five-storey'))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene,OUT/'frame.glb')
    compare("frame", "brackets")
