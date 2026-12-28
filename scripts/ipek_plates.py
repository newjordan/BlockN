"""OPENBLAS_NUM_THREADS=1 python -m scripts.ipek_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.ipek import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'ipek.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"ipek":True})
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
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.55,.64,-1], [36,17,-12], 182, None),
        ('court', [-.52,.72,-1], [60,8,Z], 106, None),
        ('interior', [-.38,.47,-1], [36,5,Z], 32, (2,Z-5.9)),
        ('section', [-1,.07,0], [87.5,9,Z], 83, (0,87.5)),
        ('skeins', [.4,.22,-1], [72,5,Z-10], 27, None),
        ('races', [-.94,.46,-.35], [72,4,Z], 41, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        keep = [slice(None),(lo>20.99)&(abs(z)<38.1),(lo>24)&(hi<48)&(tri[:,:,1].max(1)<10.41),
                lo>84.99,(lo>60)&(hi<84)&(z<-7)&(z>-13),(lo>49)&(abs(z)<7)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'ipek-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   IPEK   /   SILK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'ipek.png')


if __name__ == '__main__':
    main()
