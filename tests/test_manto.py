from collections import Counter
import numpy as np
import pytest
from core.architecture import manto
from core.architecture.timber_monuments import builder


def aligned(parts):
    pins = [m.centroid[:2] for r,m in parts if r in ('journal','knuckle')]
    arms = [m for r,m in parts if r=='arm']
    hits = Counter()
    for arm in arms:
        if not arm.is_volume or arm.euler_number!=-4:
            return False
        for i,p in enumerate(pins):
            radii = np.linalg.norm(arm.vertices[:,:2]-p,axis=1)
            if np.isclose(radii,.092).sum()==16:
                hits[i]+=1
    return len(pins)==26 and sorted(hits.values())==[1]*4+[2]*22


@pytest.mark.parametrize('pitch',[1.6,1.85,2,2.35,2.55,2.6])
def test_travel(pitch):
    parts = list(manto.scissors(pitch))
    assert aligned(parts)
    hubs = [m.centroid[1] for r,m in parts if r=='journal']
    assert np.allclose(np.diff(hubs),-pitch)


@pytest.mark.parametrize('role',['arm','journal','knuckle'])
def test_racking(role):
    parts = list(manto.scissors(2.4))
    next(m for r,m in parts if r==role).apply_translation([.12,0,0])
    assert not aligned(parts)


@pytest.mark.parametrize('role',['tail','batten','cotter','journal'])
def test_retention(role):
    parts = dict(manto.pivot())
    rail = next(m for r,m in manto.curtain(2) if r=='batten')
    parts['batten'] = rail.apply_translation([8,-21,0])
    def seated():
        t,b,c,j = (parts[k] for k in ('tail','batten','cotter','journal'))
        def fits(socket,stock,axes):
            return all(np.isclose(socket.vertices[:,axes],p).all(1).any() for p in stock.bounding_box.vertices[:,axes])
        return (t.euler_number==b.euler_number==0 and fits(b,t,[0,1]) and fits(t,c,[1,2])
                and np.isclose(c.bounds[1,2],b.bounds[0,2]) and np.isclose(t.bounds[1,2],j.bounds[0,2]))
    assert seated()
    parts[role].apply_translation([0,0,.05])
    assert not seated()


def test_temple():
    counts = Counter(r for r,m in builder('manto')())
    assert counts['arm']==64 and counts['knuckle']==72 and counts['cotter']==32
    assert counts['string']==336 and counts['rib']==2352 and counts['kurin']==9
    assert counts.total()>20000
