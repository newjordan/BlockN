"""OPENBLAS_NUM_THREADS=1 python -m scripts.hortus_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.hortus import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'hortus.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"hortus":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:500]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    boxes[:,:,1] -= 12-c.b
    tri[:,:,1] -= 12-c.b
    errors = list(faults(c, tri))
    assert not errors, errors[:8]
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'processional route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    # Keep entire stones at crop boundaries, including through the stair cheeks.
    scene = trimesh.load_scene(path, process=False)
    counts = [len(scene.geometry[scene.graph[n][1]].faces) for n in scene.graph.nodes_geometry]
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.77,-.58], [X-14,12,Z-18], 248, None),
        ('terraces', [.55,.83,-1], [X,1,Z-61], 108, None),
        ('interior', [.13,.22,1], [X,3,Z-10], 14, None),
        ('section', [.04,.14,1], [X,9,Z-94], 54, None),
        ('theatre', [.37,1,1], [X,-5,Z-94], 24, None),
        ('garden', [-.45,.91,-1], [X+12,-2,Z-42], 26, None),
        ('bridge', [1,.27,-.38], [X,0,Z-12], 46, None),
        ('ward', [1,.18,-.12], [X+18,-3,Z-72], 23, None),
    ]):
        keep = {'exterior':slice(None),'terraces':t>23,'interior':(t>6)&(t<24),
                'section':t>93.9,'theatre':(t>83)&(h<0),'garden':(abs(t-42)<12)&(u>3)&(h<1),
                'bridge':(t>0)&(t<24.1),'ward':(t>60)&(t<84)&(u>12)&(u<21)}[name]
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'hortus-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   HORTUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'hortus.png')


if __name__ == '__main__':
    main()
