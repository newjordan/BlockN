"""Run python -m scripts.carriage_plates with optional preserved spur.glb baseline."""
import numpy as np
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build, projection
from core.architecture.burgeltz import carriage_route
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds, paved_below
from core.architecture.io import export_mesh_artifact
from .castle_plates import OUT, geometry, view


def audit(tri, boxes):
    flags = [Bounds(a, b) for a, b in boxes if a[0] < -8 and b[0] > -10 and a[2] < -13]
    lo, hi = tri.min(1), tri.max(1)
    for lane in carriage_route():
        assert paved_below(lane, flags), lane
        # Clip actual surfaces, including the nonconvex rock, against all six planes.
        a, b = np.array(lane.low)+1e-5, np.array(lane.high)-1e-5
        faces = tri[((hi > a) & (lo < b)).all(1)]
        for axis in range(3):
            faces = np.roll(faces, -1, axis=2)
            faces, _ = projection._clip_near(faces, a[axis])
            faces, _ = projection._clip_near(-faces, -b[axis])
            faces = -faces
        assert not len(faces), (lane, faces[:1])


def sheet(source, name):
    tri, rgb, boxes = geometry(OUT / f'{source}.glb')
    print(name, len(boxes), 'members;', len(tri), 'faces')
    if name == 'carriage':
        audit(tri, boxes)
        print('clear and paved:', len(list(carriage_route())))
    plate = Image.new('RGB', (1800, 1280), '#23272a')
    for i, (label, direction, center, span, cut) in enumerate([
        ('exterior', [-.64, .42, -1], [0, 19, -5], 85, None),
        ('interior', [-.22, .14, -1], [-8.8, 8, -15], 11, (2, -18)),
        ('section', [-1, 0, 0], [-8.8, 9, -24], 29, (0, -8.8)),
        ('gatehouse', [.09, .08, -1], [-8.8, 8, -23], 13, None),
    ]):
        im = view(tri, rgb, direction, center, span, (1350, 900), cut)
        im.save(OUT / f'{name}-{label}.png')
        x, y = i % 2 * 900, i // 2 * 640
        plate.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(plate).text((x+20, y+608), f'BURG ELTZ   /   {name.upper()}   /   {label.upper()}',
                                   fill='white', font_size=17)
    plate.save(OUT / f'{name}.png')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    result = build(BuildRequest(product=EIFEL, detail='concept', seed=41))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status != 'pass']
    export_mesh_artifact(result.scene, OUT / 'carriage.glb')
    sheet('carriage', 'carriage')
    if (OUT / 'spur.glb').exists():
        sheet('spur', 'carriage-before')
