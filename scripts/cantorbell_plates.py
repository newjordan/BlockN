"""OPENBLAS_NUM_THREADS=1 python -m scripts.cantorbell_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.cantorbell import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'cantorbell.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"cantorbell":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [str(c)[:500] for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    c.b = 2.52
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.74,-.46], [X-12,14,Z+24], 294, None),
        ('bellroad', [1,.57,.4], [X+16,13,Z], 163, None),
        ('interior', [.18,.21,-1], [X+20,18,Z-50], 39, (2,Z-56)),
        ('section', [-1,.08,-.04], [X+20,16,Z-49], 65, (0,X+19)),
        ('truck', [.7,.35,-1], [X+20,17,Z+18], 10, None),
        ('moulds', [-.5,1,-.42], [X+20,10,Z-52], 48, None),
        ('table', [1,.74,-.8], [X+12,16,Z+65], 34, None),
        ('descent', [-.22,.42,-1], [X+15,11,Z-50], 31, (2,Z-61)),
    ]):
        t = Z-tri[:,:,2].mean(1)
        u = tri[:,:,0].mean(1)-X
        h = tri[:,:,1].mean(1)
        keep = {
            'exterior':slice(None),'bellroad':u>-3,'interior':t>28,'section':t>27,
            'truck':(abs(t+18)<6)&(u>16),'table':(t<-50)&(u>-6),
            'moulds':(t>32)&(h<16)&(u>9)&(u<29),
            'descent':(u>10)&(t>32)&(h<20),
        }[name]
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1],center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'cantorbell-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   CANTOR    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'cantorbell.png')


if __name__ == '__main__':
    main()
