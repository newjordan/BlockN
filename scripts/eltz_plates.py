"""Burg Eltz south scarp: python -m scripts.eltz_plates."""
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.io import export_mesh_artifact
from .castle_plates import OUT, geometry, view


def sheet(name):
    tri, rgb, boxes = geometry(OUT / f'{name}.glb')
    print(name, len(boxes), 'members;', len(tri), 'faces')
    plate = Image.new('RGB', (1800, 1280), '#23272a')
    for i, (label, direction, center, span, cut) in enumerate([
        ('exterior', [-.58, .36, 1], [0, 19, -3], 86, None),
        ('interior', [-.45, .48, -1], [-6, 13, 16], 49, (2, 14)),
        ('section', [-1, 0, 0], [-14.6, 11, 11], 40, (0, -14.6)),
        ('bastion', [-.65, .18, 1], [-9, 6, 20], 28, None),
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
    export_mesh_artifact(result.scene, OUT / 'spur.glb')
    for name in ('spur-before', 'spur'):
        if (OUT / f'{name}.glb').exists():
            sheet(name)
