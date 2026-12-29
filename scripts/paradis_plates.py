"""OPENBLAS_NUM_THREADS=1 python -m scripts.paradis_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.paradis import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'paradis.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"paradis":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:500]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path, inks={
        'cloister_pier': (192,159,119), 'pier_capital': (238,204,155),
        'cloister_floor': (200,186,154), 'cloister_rib': (232,210,166),
        'cloister_web': (144,108,81), 'nave_arcade': (222,195,147),
        'spire': (55,101,108), 'approach_step': (232,198,152),
        'bell_beam': (196,109,55)})
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    boxes[:,:,1] -= 12-c.b
    tri[:,:,1] -= 12-c.b
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'processional route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    # Keep entire stones at crop boundaries, including through the water races.
    scene = trimesh.load_scene(path, process=False)
    counts = [len(scene.geometry[scene.graph[n][1]].faces) for n in scene.graph.nodes_geometry]
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    # Cutaway inks keyed to the reloaded unit dimensions, not author placements.
    sizes = np.round(boxes[:,1]-boxes[:,0], 3)
    for dims, ink in [((1.2,.35,3),(34,175,201)), ((1.2,3,.3),(99,213,233)),
                      ((1.2,1.71,1.44),(49,172,192)), ((2,.38,1.44),(34,175,201)),
                      ((.26,.2,.26),(231,69,73))]:
        mask = np.repeat((sizes==dims).all(1),counts)
        rgb[mask] = rgb[mask,:1]/200 * ink
    mask = np.repeat((sizes[:,0]==.49)&(sizes[:,2]==.49), counts)
    rgb[mask] = rgb[mask,:1]/196 * [53,139,76]
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.82,-.55], [X-14,12,Z-32], 290, None),
        ('gardens', [.54,.85,1], [X,13,Z-77], 162, None),
        ('interior', [.22,-.14,1], [X,4,Z-19], 21, None),
        ('section', [1,.08,-.1], [X,15,Z-60], 139, None),
        ('lavabo', [.6,.24,1], [X,29,Z-111], 92, None),
        ('bridge', [.62,.22,-1], [X,0,Z-15], 57, None),
        ('cascade', [-.72,.68,1], [X+5,4,Z-60], 18, None),
        ('spring', [.42,.78,1], [X,10,Z-111], 15, None),
    ]):
        keep = {'exterior':slice(None),'gardens':t>30,'interior':(t>12)&(t<30),
                'section':(t>0)&(u<.1),'lavabo':t>102,'bridge':(t>0)&(t<30),
                'cascade':(t>54)&(t<66)&(u>0)&(u<11)&(h<8),
                'spring':(t>104)&(abs(u)<7)&(h<12)}[name]
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'paradis-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   LES DEGRES DU PARADIS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'paradis.png')


if __name__ == '__main__':
    main()
