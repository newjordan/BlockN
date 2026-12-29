"""OPENBLAS_NUM_THREADS=1 python -m scripts.froment_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np


from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.froment import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'froment.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"froment":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
    # Keep entire stones at crop boundaries, including through the slides.
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    for i, (name, eye, center, span, keep) in enumerate([
        ('exterior', [1,.74,-.5], [X-12,10,Z-45], 325, slice(None)),
        ('wharf', [.58,.56,-1], [X,-7,Z-112], 92, (t>72)|((t>65)&(h<-12))),
        ('interior', [.28,.16,1], [X,-5,Z-93], 21, (t>87)&(u<9)&(h<-.8)),
        ('section', [1,.08,-.06], [X,-4,Z-83], 165, (t>5)&(u<.1)),
        ('bins', [.54,.67,-1], [X,-2,Z-48], 79, (t>22)&(t<72)),
        ('balance', [.58,.29,1], [X+6,-6.6,Z-93], 9, (t>90)&(t<96)&(u>3)&(u<8.8)&(h<-3)),
        ('chute', [.72,.32,-1], [X+9,-12,Z-120], 29, (t>111)&(t<129)&(u>3)&(h<-2)),
        ('bridge', [1,.31,-.42], [X,-7,Z-90], 58, (t>72)&(t<108)),
    ]):
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), None)
        im.save(OUT / f'froment-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   LE POIDS DU FROMENT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'froment.png')


if __name__ == '__main__':
    main()
