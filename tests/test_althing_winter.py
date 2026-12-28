from collections import Counter
import numpy as np
import pytest
from core.architecture.althing_winter import lock, height
from core.architecture.timber_monuments import builder


def audit(parts):
    west,east,dog = parts.values()
    for m,x in ((west,-1),(east,0),(dog,-.68)):
        assert m.is_volume and np.isclose(m.bounds[0,0],x)
        assert np.allclose(m.bounds.mean(0)[1:],[.6,0])
    # Match the eight reentrant corners of each rebate to the sliding dog.
    for m,s in ((west,-1),(east,1)):
        for x in (.38,.68):
            for y in (.20,1.):
                for piece in (m,dog):
                    assert np.isclose(piece.vertices[:,:2],[s*x,y]).all(1).sum()==2
    assert west.volume+east.volume+dog.volume*.72/1.08==pytest.approx(2*1.2*.72)


def test_key():
    audit(dict(lock()))


@pytest.mark.parametrize('role',['west','east','dog'])
@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('sign',[-1,1])
def test_damage(role,axis,sign):
    parts = dict(lock())
    parts[role].apply_translation(sign*.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts)


def test_vaults():
    counts = Counter()
    for role,m in builder('althing_winter')():
        counts[role]+=1
        if role in ('arch','haunch'):
            i = round(m.bounds.mean(0)[0]/28)
            a = 4.8+.85*abs(i)
            for x,y,z in m.vertices:
                u = abs(x-28*i)
                if role=='arch':
                    assert min(abs(y-height(u,a)-v) for v in (0,1.2))<1e-8
                else:
                    assert min(abs(y-4),abs(y-4-(12-u)*(height(11,a)-4)))<1e-8
    assert counts['plinth']==7 and counts['dog']==95
    assert counts['arch']==2090 and counts['post']==counts['haunch']==190
    assert sum(counts[r] for r in ('moss','grass','peat'))==16514
