from dataclasses import replace

import numpy as np
import trimesh

from core.architecture import BuildRequest
from core.architecture.cathedral import Cathedral
from core.architecture.cloister import chapter_house


def seated(parts):
    # Probe coincident material surfaces, not overlapping bounding boxes.
    units = {}
    for p in parts:
        if p.block_type == 'MESH':
            mesh = trimesh.Trimesh(np.array(p.parameters['vertices'])*p.dimensions,
                                   p.parameters['faces'], process=False)
        else:
            mesh = trimesh.creation.box(p.dimensions)
        units.setdefault(p.parameters['unit'], []).append(mesh.apply_translation(p.position))

    def contact(a,b,point):
        return all(any(trimesh.proximity.closest_point_naive(m,[point])[1][0]<1e-6
                       for m in units.get(unit,())) for unit in (a,b))

    for x in np.linspace(.25,8.75,5):
        for s in (-1,1):
            for a,b,z,y in [('plate','tie',2.25,-.24),('tie','principal',2.3,0),
                            ('king','principal',.1,1.9),('king','strut',.1,.2),
                            ('strut','principal',1.08,.9095),('principal','batten',.65,1.575)]:
                if not contact(a,b,[x,6.85+y,s*z]):
                    return False
    return True


def test_chapter_roof_load_path():
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept'))
    chapter_house(c,0,0)
    frame = [p for p in c.placements if p.role=='chapter_frame']
    assert all(p.substance=='oak' for p in frame)
    assert c.counts['chapter_slate']==90
    assert seated(frame)
    for unit in ('plate','tie','principal','strut','king'):
        p = next(p for p in frame if p.parameters['unit']==unit)
        rest = [q for q in frame if q.id!=p.id]
        assert not seated(rest)
        assert not seated(rest+[replace(p,position=np.add(p.position,[0,.45,0]))])
