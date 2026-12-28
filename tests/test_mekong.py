from collections import Counter
from math import sin, cos, pi
import numpy as np
import pytest
from core.architecture.mekong import quadrant, PITCH, weave
from core.architecture.timber_monuments import builder


def seated(parts,a):
    x,y = .8*cos(a),.8*sin(a)
    centers = [(u,v,z) for z in (-.22,.22) for u,v in
               [(0,0),(.8*cos(PITCH),-.4),(.8,0),(.8*cos(PITCH),.4)]]
    centers.extend([(0,0,0),(x,y,0)])
    for mesh,c in zip(parts[:10],centers):
        r = np.linalg.norm((mesh.vertices-c)[:,:2],axis=1)
        ring = mesh.vertices[r<.11]
        if len(ring)!=64 or not np.allclose(ring.mean(0),c) or not np.allclose(r[r<.11],.0738):
            return False
    return np.allclose(parts[10].bounds.mean(0),0) and (
        len(parts)==11 or np.allclose(parts[11].bounds.mean(0),[x,y,0]))


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(12))
def test_damage(index,axis):
    parts = [m for _,m in quadrant(-PITCH)]
    assert seated(parts,-PITCH)
    parts[index].apply_translation(axis*.025)
    assert not seated(parts,-PITCH)


def test_index():
    with pytest.raises(ValueError):
        list(quadrant(.1))
    for a in np.linspace(-PITCH,PITCH,61):
        parts = [m for _,m in quadrant(a,False)]
        assert seated(parts,a)
        assert max(m.bounds[1,2] for m in parts[:4]) < parts[9].bounds[0,2]
        assert min(m.bounds[0,2] for m in parts[4:8]) > parts[9].bounds[1,2]
    for a in (-PITCH,0,PITCH):
        parts = [m for _,m in quadrant(a)]
        assert seated(parts,a) and all(m.is_volume for m in parts)
        area = 16*.0738**2*sin(pi/16)
        assert sum(m.volume for m in parts[:4])==pytest.approx((1.25*1.2-4*area)*.16)
        assert sum(m.volume for m in parts[8:10])==pytest.approx((3.93*.28-2*area)*.24)
        for peg in parts[10:]:
            assert np.linalg.norm((peg.vertices-peg.bounds.mean(0))[:,:2],axis=1).max()<.0738*cos(pi/32)


def test_interlace():
    mesh = iter(weave())
    for i in range(28):
        for j in range(32):
            warp,weft = next(mesh)[1],next(mesh)[1]
            assert warp.is_volume and weft.is_volume
            # Leading-edge mean height relative to transverse hoop at same z.
            def edge(m):
                return m.vertices[m.vertices[:,2]==m.bounds[0,2],1].mean()
            assert (-1)**(i+j)*(edge(warp)-edge(weft))>.06


def test_market():
    counts = Counter(role for role,_ in builder('mekong')())
    assert counts['weft']==counts['warp']+counts['cane']==8064
    assert counts['spar']==counts['detent']==27 and counts['rack']==162
    assert counts['tray']==81 and counts['pole']==9 and counts['board']==432
