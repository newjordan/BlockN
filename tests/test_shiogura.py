from collections import Counter
import numpy as np
import pytest
from core.architecture.shiogura import windlass
from core.architecture.timber_monuments import builder


def fitted(saddle,lid,left,right,axle):
    def has(m,p):
        return np.isclose(m.vertices,p,atol=1e-7).all(1).any()
    for z in np.unique(saddle.vertices[:,2]):
        for p in axle.vertices:
            if p[2]>0 or np.linalg.norm(p[:2]-[0,16])<.01:
                continue
            if not has(lid if p[1]>16 else saddle,[*p[:2],z]):
                return False
        for key in (left,right):
            for p in key.vertices:
                if p[2]>key.centroid[2]:
                    continue
                ends = key.vertices[key.vertices[:,2]>key.centroid[2]]
                q = min(ends,key=lambda q:np.linalg.norm(q[:2]-p[:2]))
                if not has(saddle,p+(q-p)*(z-p[2])/(q[2]-p[2])):
                    return False
    return True


@pytest.mark.parametrize('station',range(2))
@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',np.eye(3))
def test_bearing_damage(station,part,axis):
    parts = [m for r,m in windlass(4) if r in ('saddle','lid','key','axle')]
    joint = parts[4*station:4*station+4]+parts[-1:]
    # Axial slide is free in the bearing; check designed end projection separately.
    def registered():
        return fitted(*joint) and np.allclose(joint[-1].bounds[:,2],[-3.25,2.55])
    assert registered()
    joint[part].apply_translation(.06*axis)
    assert not registered()


@pytest.mark.parametrize('height',[0,4,8,12])
def test_lift(height):
    parts = list(windlass(height))
    for r,m in parts:
        if r=='rope':
            assert np.allclose(m.bounds[:,1],[height+1.6,16])
        if r=='pallet':
            assert m.bounds[0,1]==pytest.approx(height)
    with pytest.raises(ValueError):
        list(windlass(13))


def test_quay():
    counts = Counter(r for r,m in builder('shiogura')())
    assert counts['saddle']==counts['lid']==4 and counts['key']==8
    assert counts['tray']==counts['salt']==640 and counts['kawara']==10560
    assert counts['tread']==120 and counts['axle']==2
