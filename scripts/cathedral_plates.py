"""python -m scripts.cathedral_plates [--reload]; preserve before.glb."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build, projection
from core.architecture.io import export_mesh_artifact
from core.architecture.grammar import Bounds, paved_below
from .castle_plates import geometry, view

OUT = Path('build/apprenticeship/cathedrals-masonry-showcase')


def clear_nave(boxes):
    route = Bounds((-1, .45, -29.95), (1, 2.65, 0))
    stones = [Bounds(*b) for b in boxes if b[0][1] < 2.65]
    return paved_below(route, stones) and not any(route.intersects(b) for b in stones)


def sheet(name):
    tri, rgb, boxes = geometry(OUT / f'{name}.glb')
    print(name, len(boxes), 'members;', len(tri), 'faces; clear nave:', clear_nave(boxes))
    assert clear_nave(boxes)
    size = (1120, 1120)
    plate = Image.new('RGB', (1280, 1360), '#252931')
    for i, (label, eye, center, span, cut) in enumerate([
        ('west', [-.19, .12, -1], [0, 24, -6], 59, None),
        ('interior', [0, 2, -27.9], [0, 8, -9], None, None),
        ('section', [-1, 0, 0], [0, 16, 0], 67, (0, 0)),
        ('portal', [-.21, .06, -1], [0, 5.65, -27], 12, None),
    ]):
        if span:
            im = view(tri, rgb, eye, center, span, size, cut)
        else:
            depth, ids = projection.perspective(tri, eye, center, *size, hfov=86)
            color = rgb[ids] * (.65 + .45*np.exp(-depth/25))[:, :, None]
            color[ids < 0] = (236, 231, 217)
            im = Image.fromarray(color.clip(0, 255).astype('uint8'))
        im.save(OUT / f'{name}-{label}.png')
        x, y = i % 2 * 640, i // 2 * 680
        plate.paste(im.resize((640, 640), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(plate).text((x+16, y+648), f'HIGH GOTHIC   /   {name.upper()}   /   {label.upper()}',
                                   fill='white', font_size=17)
    plate.save(OUT / f'{name}.png')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', seed=41))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene, OUT / 'orders.glb')
    for name in ('before', 'orders'):
        sheet(name)
