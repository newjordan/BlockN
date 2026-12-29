"""OPENBLAS_NUM_THREADS=1 python -m scripts.asile_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np


from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.asile import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'asile.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"asile":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
        'bell_beam': (164,85,43), 'bell': (66,116,111)})
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    boxes[:,:,1] -= 20-c.b
    tri[:,:,1] -= 20-c.b
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'processional route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    # Keep entire stones at crop boundaries, including through the fans.
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    for i, (name, eye, center, span, keep) in enumerate([
        ('exterior', [1,.66,-.72], [X-10,12,Z-9], 242, slice(None)),
        ('hospice', [.52,.65,-1], [X,0,Z-41], 116, t>0),
        ('interior', [.22,-.35,1], [X,5,Z-21], 16, (t>15)&(t<30)&(u<2.95)&(h<8.2)),
        ('section', [1,.1,-.12], [X,-3,Z-28], 94, (t>0)&(u<.1)),
        ('galleries', [1,.24,-.44], [X-24,-3,Z-49], 46, (u<-12)&(t>36)&(t<55)),
        ('stair', [.48,1,-.54], [X,-5,Z-48], 48, (t>35.9)&(abs(u)<11.6)&(h<1)),
        ('fans', [.25,-1,.43], [X,7,Z-18], 15, (t>10)&(t<26)&(h>5.6)),
        ('bridge', [1,.25,-.36], [X,-3,Z-18], 60, (t>0)&(t<36)&(abs(u)<4.1)),
    ]):
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), None)
        im.save(OUT / f'asile-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   NOTRE-DAME DE L ASILE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'asile.png')


if __name__ == '__main__':
    main()
