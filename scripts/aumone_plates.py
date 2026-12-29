"""OPENBLAS_NUM_THREADS=1 python -m scripts.aumone_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.aumone import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'aumone.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"aumone":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
        ('exterior', [1,.82,-.55], [X-14,12,Z-20], 263, None),
        ('wards', [.62,.85,-1], [X,1,Z-50], 130, None),
        ('interior', [.12,.13,-1], [X,-1,Z-82], 29, (2,Z-91)),
        ('section', [1,.08,-.1], [X,-1,Z-84], 35, None),
        ('beds', [.34,.47,-1], [X+12,-1,Z-50], 16, None),
        ('crossing', [.62,.22,-1], [X,0,Z-13], 44, None),
        ('bread', [.5,.55,-1], [X+3,-8,Z-78], 11, None),
        ('stair', [.24,.72,-1], [X,-3,Z-48], 65, None),
    ]):
        keep = {'exterior':slice(None),'wards':t>0,'interior':t>71.99,
                'section':(t>71.99)&(u<.1),'beds':(t>41)&(t<53.8)&(u>8)&(u<16)&(h<3),
                'crossing':(t>0)&(t<24),'bread':(t>72)&(t<84)&(u>0)&(h<-6),
                'stair':(t>23)&(t<72)&(abs(u)<10)&(h<2)}[name]
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'aumone-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   SAINTE-AUMÔNE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'aumone.png')


if __name__ == '__main__':
    main()
