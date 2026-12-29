"""OPENBLAS_NUM_THREADS=1 python -m scripts.vinea_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.vinea import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'vinea.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"vinea":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'processional route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    # Keep entire stones at crop boundaries, including through the stair cheeks.
    scene = trimesh.load_scene(path, process=False)
    counts = [len(scene.geometry[scene.graph[n][1]].faces) for n in scene.graph.nodes_geometry]
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.82,-.55], [X-14,12,Z-11], 238, None),
        ('terraces', [.53,.79,-1], [X,0,Z-55], 93, None),
        ('interior', [-1,.19,-.07], [X+9,-1,Z-57], 15, (0,X+7)),
        ('section', [.04,.13,-1], [X,0,Z-57], 49, (2,Z-58)),
        ('press', [.42,.39,-1], [X-11,-.4,Z-38], 10, None),
        ('vintage', [-.48,.66,-1], [X+11,-6,Z-76], 25, None),
        ('bridge', [1,.32,-.46], [X,-2,Z-15], 49, None),
        ('descent', [.34,.67,-1], [X,-4,Z-57], 70, None),
    ]):
        keep = {'exterior':slice(None),'terraces':t>29,'interior':(abs(t-57)<3.4)&(u<21),
                'section':abs(t-57)<3.5,'press':(abs(t-39)<2.48)&(abs(u+11)<2.49)&(h<3),
                'vintage':(t>71)&(u>2)&(h<-4),'bridge':(t<30.01)&(abs(u)<5),
                'descent':(t>29)&(abs(u)<10)&(h<1)}[name]
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'vinea-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   VINEA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'vinea.png')


if __name__ == '__main__':
    main()
