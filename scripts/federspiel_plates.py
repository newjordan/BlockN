"""OPENBLAS_NUM_THREADS=1 python -m scripts.federspiel_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.stone_routes import blocked
from core.architecture.federspiel import route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'federspiel.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.message,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(blocked(tri[tri[:,:,0].max(1)>82],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.56,.6,1], [33,11,49], 249, None),
        ('interior', [-1,.3,-.22], [124,17,90], 26, (0,115)),
        ('section', [0,0,-1], [116,18,80.5], 69, (2,80.5)),
        ('vice', [.35,.14,-1], [137,22,80.5], 32, (2,80.5)),
        ('court', [-1,.76,.32], [121,16,80.5], 55, None),
        ('bridge', [.3,.32,-1], [109,15,80], 83, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'federspiel-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   FEDERSPIEL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'federspiel.png')


if __name__ == '__main__':
    main()
