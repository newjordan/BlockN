"""OPENBLAS_NUM_THREADS=1 python -m scripts.vesper_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.vesper import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'vesper.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"foundry":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    c.b = 2.52
    errors = list(faults(c, boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; casting beds, stairs, pattern walks and flues clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.75,-.65], [15,12,-23], 177, None),
        ('yard', [.48,.85,-1], [X,5,Z-49], 49, None),
        ('interior', [.14,.22,-1], [X,4,Z-30], 19, (2,Z-37)),
        ('section', [-1,.08,.08], [X,7,Z-52], 37, (0,X+5)),
        ('gallery', [-1,.12,-.22], [X+11,7,Z-56], 16, (0,X+9)),
        ('bronze', [-.45,1,1], [X-5,0,Z-51], 10, None),
    ]):
        keep = slice(None)
        if name != 'exterior':
            u = abs(tri[:,:,0].mean(1)-X)
            v = tri[:,:,2].mean(1)-Z
            keep = (u<14) & (v<-12)
            if name == "bronze":
                keep &= (u<8.1) & (v<-46) & (v>-56)
            if name == "interior":
                keep &= v>-39
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+2.52,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'vesper-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   VESPER    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'vesper.png')


if __name__ == '__main__':
    main()
