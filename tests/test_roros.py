from collections import Counter
from itertools import product
from math import cos,sin
import numpy as np
import pytest
from core.architecture.roros import quadrant, STOPS
from core.architecture.timber_monuments import builder


def race(m,x,y,z,r,d):
    v = m.vertices-[x,y,z]
    ring = v[np.isclose(np.linalg.norm(v[:,:2],axis=1),r)]
    return (len(ring)==64 and np.allclose(ring.mean(axis=0),0) and
            np.allclose(abs(ring[:,2]),d/2))


def aligned(parts,a):
    lever,journal,*rest = parts
    if not race(journal,0,0,1.6,.164,.32):
        return False
    for socket,t in zip(rest,STOPS):
        if not race(socket,1.55*cos(t),1.55*sin(t),1.6,.164,.32):
            return False
    for pin,r in zip(rest[-2:],(0,1.55)):
        x,y = r*cos(a),r*sin(a)
        if not race(pin,x,y,1.49,.16,.78) or not race(lever,x,y,1.25,.164,.3):
            return False
    return True


@pytest.mark.parametrize('a,index',list(product(STOPS,[0,1,2,3,4,-2,-1])))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)]))
def test_shift(a,index,delta):
    parts = [m for _,m in quadrant(a)]
    assert aligned(parts,a)
    parts[index].apply_translation(.03*delta)
    assert not aligned(parts,a)


def test_dump():
    for a in np.linspace(STOPS[-1],0,41):
        parts = dict(quadrant(a,False))
        assert 'bolt' not in parts and parts['lever'].is_volume
        assert race(parts['lever'],1.55*cos(a),1.55*sin(a),1.25,.164,.3)
        assert parts['lever'].bounds[1,2]<parts['socket'].bounds[0,2]
        if a not in STOPS:
            with pytest.raises(ValueError):
                list(quadrant(a))


def test_works():
    counts = Counter()
    for role,m in builder('roros')():
        counts[role]+=1
        if role=='wheel':
            assert (m.vertices[:,1]-11-.25*m.vertices[:,0]).min()==pytest.approx(0,abs=1e-7)
    assert counts['bolt']==counts['pivot']==18 and counts['socket']==54
    assert counts['wheel']==36 and counts['mast']==30 and counts['kiln']==84
    assert counts['shake']==18432 and counts['slate']==7392
