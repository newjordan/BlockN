"""OPENBLAS_NUM_THREADS=1 python -m scripts.granarium_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.granarium import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'granarium.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"granarium":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
        ('terraces', [.5,.87,-1], [X,0,Z-48], 92, None),
        ('interior', [-.14,.13,-1], [X,3.8,Z-12], 15, (2,Z-19)),
        ('section', [-1,.08,.03], [X+6,-2,Z-48], 60, (0,X+6)),
        ('hoist', [.58,.26,-1], [X+7,-1,Z-43], 17, None),
        ('bins', [-.55,.7,1], [X+15,-3,Z-52], 32, None),
        ('bridge', [1,.32,-.46], [X,2,Z-12], 53, None),
        ('descent', [.34,.67,-1], [X,-4,Z-48], 61, None),
    ]):
        keep = {'exterior':slice(None),'terraces':t>23.99,'interior':(t>0)&(t<24)&(abs(u)<4),
                'section':(t>23.99)&(u<10),'hoist':(abs(t-43)<4)&(abs(u-7)<5),
                'bins':(abs(t-52)<5)&(u>0)&(h<-2),'bridge':(t<24)&(t>0)&(abs(u)<5),
                'descent':(t>23.99)&(abs(u)<10)&(h<0)}[name]
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'granarium-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   GRANARIUM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'granarium.png')


if __name__ == '__main__':
    main()
