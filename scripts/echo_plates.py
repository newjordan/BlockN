"""OPENBLAS_NUM_THREADS=1 python -m scripts.echo_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.echo import clear, Bounds, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'echo.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[1]>19 and hi[2]>100]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'music routes clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.57,.55], [-8,33,81], 287, None),
        ('palace', [.95,.59,-1], [-34,27,171], 116, None),
        ('interior', [.19,.44,-1], [-34,40,181], 41, None),
        ('section', [1,.08,.04], [-34,28,171], 94, (0,-32.3)),
        ('organ', [.12,.17,-1], [-34,43,188], 25, None),
        ('descent', [.6,.65,-1], [-24,33,169], 46, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = z>150.401
            if name=='interior':
                keep &= (z>169) & (abs(x+34.3)<10) & (y<51) & (y>33)
            if name=='organ':
                keep &= (z>185) & (y>35) & (abs(x+34.3)<9.4)
            if name=='descent':
                keep &= (x>-37) & (z<189) & (z>153) & (y>25) & (y<42) & ((x>-24.3)|(y<33.5))
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'echo-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   ECHO    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'echo.png')


if __name__ == '__main__':
    main()
