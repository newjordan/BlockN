"""OPENBLAS_NUM_THREADS=1 python -m scripts.papier_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np


from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.papier import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'papier.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"papier":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:500]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    counts = []
    tri, rgb, boxes = geometry(path, face_counts=counts, inks={
        'cloister_pier': (192,159,119), 'pier_capital': (238,204,155),
        'cloister_floor': (200,186,154), 'cloister_rib': (232,210,166),
        'cloister_web': (144,108,81), 'nave_arcade': (222,195,147),
        'spire': (55,101,108), 'approach_step': (232,198,152),
        'bell': (66,116,111)})
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    boxes[:,:,1] -= 12-c.b
    tri[:,:,1] -= 12-c.b
    errors = list(faults(c, tri))
    assert not errors, errors[:8]
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'mill route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    # Keep entire stones at crop boundaries, including through the ribs.
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    for i, (name, eye, center, span, keep) in enumerate([
        ('exterior', [1,.66,-.72], [X-10,12,Z-9], 242, slice(None)),
        ('mill', [.63,.7,-1], [X-6,2,Z-30], 96, t>0),
        ('interior', [.13,-.2,1], [X,4,Z-14], 16, (t>5)&(t<25)&(abs(u)<3.5)&(h<8.3)),
        ('section', [1,.12,-.12], [X,1,Z-28], 92, (t>0)&(u<.1)),
        ('pools', [-.6,.9,.42], [X-16,-2,Z-42], 38, (u<-9)&(t>29)),
        ('wheel', [1,.39,.55], [X+5,2,Z-39], 14, (t>34)&(t<46)&(u<8)&(u>-1)&(h<5)),
        ('stamps', [-.55,.66,-1], [X-3,2,Z-41], 16, (t>36)&(t<45)&(u<3)&(u>-8)&(h<4)),
        ('race', [1,.5,-.4], [X+3,-2,Z-17], 41, (t>0)&(t<30)),
    ]):
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), None)
        im.save(OUT / f'papier-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   MOULIN DES FILIGRANES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'papier.png')


if __name__ == '__main__':
    main()
