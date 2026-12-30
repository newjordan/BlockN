"""OPENBLAS_NUM_THREADS=1 python -m scripts.ecluse_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np


from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.ecluse import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'ecluse.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"ecluse":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'quay route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    # Keep entire stones at crop boundaries, including through the ribs.
    centers = np.repeat(boxes.mean(1), counts, axis=0)
    t,u,h = Z-centers[:,2],centers[:,0]-X,centers[:,1]-c.b
    # Section inks by stock dimensions: distinguish water tiles and cargo
    # even when GLB oak materials share the same base colour.
    sizes = boxes[:,1]-boxes[:,0]
    for stock,ink in [((2,.25,.5),(48,157,175)), ((.69,.71,.69),(239,186,79)),
                      ((.69,.65,.69),(239,186,79)), ((.6,.88,.6),(239,186,79)),
                      ((.48,.34,.5),(164,81,47)), ((.94,.13,.94),(242,175,52))]:
        mask = np.repeat(np.isclose(sizes,stock,atol=.0001).all(1), counts) & (t>0)
        rgb[mask] = np.array(ink)*np.clip(rgb[mask].max(1)[:,None]/100,.6,1)
    for i, (name, eye, center, span, keep) in enumerate([
        ('exterior', [1,.66,-.72], [X-10,12,Z-9], 198, slice(None)),
        ('quay', [-.6,.58,1], [X-21,1,Z-24], 98, t>0),
        ('interior', [.12,-.18,1], [X,4,Z-18], 15, (t>12)&(t<24)&(abs(u)<3.5)&(h<8.3)),
        ('section', [1,.1,.13], [X,1,Z-24], 82, (t>0)&(u<.1)&(u>-10)),
        ('locks', [-.5,1,.65], [X-36,-6,Z-19], 67, (u<-11)&(t>10)&(t<29)),
        ('hoist', [-1,.16,.32], [X-7,1,Z-21], 24, (t>14)&(t<26)&(u>-11)&(u<-3)),
        ('bins', [-.4,.7,1], [X,2,Z-37], 35, (t>26)&(t<48)&(h<4)),
        ('gate', [.6,1,-.38], [X-28,-6,Z-18], 19, (t>11)&(t<24)&(u<-21)&(u>-35)),
    ]):
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), None)
        im.save(OUT / f'ecluse-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   LES ECLUSES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'ecluse.png')
    sheet.thumbnail((600,840))
    sheet.save(OUT / 'ecluse-preview.png')


if __name__ == '__main__':
    main()
