"""OPENBLAS_NUM_THREADS=1 python -m scripts.karhane_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.karhane import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'karhane.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"karhane":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())),'clear samples')
    tri[:,:,1] -= 12.5
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.56,.62,-1], [45,14,-14], 192, None),
        ('terraces', [1,.88,-.55], [80,4,Z], 138, None),
        ('interior', [-.43,.42,-1], [40,2,Z], 55, (2,Z-1.7)),
        ('section', [-1,.04,0], [40,3,Z], 68, (0,40)),
        ('sleds', [-1,.55,-.53], [69,4,Z], 36, None),
        ('freezing', [-.45,.78,-1], [101,8,Z], 42, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        keep = [slice(None),lo>21,(lo>30)&(hi<50)&(abs(z)<10),
                (lo>29)&(hi<50),(lo>50.01)&(hi<85.99)&(abs(z)<6),(lo>84)&(abs(z)<10)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'karhane-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   KARHANE   /   ICE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'karhane.png')


if __name__ == '__main__':
    main()
