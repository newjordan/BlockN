"""OPENBLAS_NUM_THREADS=1 python -m scripts.librairie_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.librairie import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'librairie.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"librairie":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
        ('ascent', [.62,.85,1], [X,10,Z-50], 122, None),
        ('interior', [.1,-.23,1], [X,21,Z-84], 42, None),
        ('section', [1,.08,-.1], [X,11,Z-52], 111, None),
        ('carrels', [-1,.33,.55], [X+6,8,Z-46], 17, None),
        ('bridge', [.62,.22,-1], [X,0,Z-10], 40, None),
        ('folio', [-1,.66,.58], [X+7.6,7.4,Z-46.35], 4, None),
        ('soffit', [.15,-1,.18], [X,30,Z-84], 36, None),
    ]):
        keep = {'exterior':slice(None),'ascent':t>0,'interior':t>84,
                'section':(t>0)&(u<.1),'carrels':(t>42)&(t<54)&(u>3)&(u<10)&(h<12),
                'bridge':(t>0)&(t<18),'folio':(t>45.1)&(t<47.6)&(u>6)&(u<8.35)&(h<9),
                'soffit':(t>72)&(h>22)}[name]
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'librairie-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   LIBRAIRIE DES CIMES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'librairie.png')


if __name__ == '__main__':
    main()
