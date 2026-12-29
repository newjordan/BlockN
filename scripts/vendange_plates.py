"""OPENBLAS_NUM_THREADS=1 python -m scripts.vendange_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np


from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.vendange import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'vendange.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"vendange":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
    boxes[:,:,1] -= 12-c.b
    tri[:,:,1] -= 12-c.b
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'processional route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    # Keep entire stones at crop boundaries, including through the must flumes.
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    # Cutaway inks keyed to the reloaded unit dimensions, not author placements.
    sizes = np.round(boxes[:,1]-boxes[:,0], 3)
    for dims in ((.8,.4,.2),(.8,.2,5.8),(.8,.2,1.8),(.8,.95,.2),(1.4,.2,4),(2,.2,2)):
        mask = np.repeat((sizes==dims).all(1),counts)
        rgb[mask] = rgb[mask,:1]/160 * [151,24,65]
    for i, (name, eye, center, span, keep) in enumerate([
        ('exterior', [1,.72,-.48], [X-12,10,Z-46], 322, slice(None)),
        ('vintage', [.5,.63,-1], [X,8,Z-92], 150, t>29),
        ('interior', [.26,.12,1], [X,-7,Z-138], 20, (t>132)&(u<10)&(h< -2.7)),
        ('section', [1,.06,-.08], [X,21,Z-94], 133, (t>28)&(u<.1)),
        ('bells', [.47,.18,1], [X,20,Z-102], 70, (t>90)&(t<114)&(h<34)),
        ('press', [.65,.45,-1], [X+6,-3,Z-82], 19, (t>78)&(t<90)&(u>0)),
        ('flume', [-.36,.34,-1], [X+6,-6,Z-105], 45, (t>84)&(t<124)&(u>0)&(h<1)),
        ('vats', [.46,.55,1], [X,-9,Z-130], 42, (t>116)&(h<-5)),
    ]):
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), None)
        im.save(OUT / f'vendange-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   LA VENDANGE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'vendange.png')


if __name__ == '__main__':
    main()
