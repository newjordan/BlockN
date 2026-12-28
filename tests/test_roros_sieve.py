from collections import Counter
import numpy as np
import pytest
from core.architecture.roros_sieve import bearing, table
from core.architecture.timber_monuments import builder


def fits(parts):
    head,foot,key,ring = parts
    if not np.allclose(ring.bounds,[[-.32,-.32,-.36],[.32,.32,.36]]):
        return False
    for m in (head,foot,key):
        v = m.vertices
        mask = (abs(v[:,0])<.2)&(v[:,1]>-1.4)&(v[:,1]<-1)
        x,y,z = v[mask].T
        if not len(x) or not np.allclose(abs(x),.09*(1+.7*z)):
            return False
        if not np.allclose([min(y),max(y)],[-1.29,-1.12]):
            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.032)
def test_damage(index,shift):
    parts = [m for _,m in bearing()]
    assert fits(parts)
    parts[index].apply_translation(shift)
    assert not fits(parts)


def test_key():
    head,foot,key,ring = [m for _,m in bearing()]
    assert all(m.is_volume for m in (head,foot,key,ring))
    assert np.isclose(head.volume+foot.volume+key.volume*.72/1.12,.9*1.3*.72)
    key.apply_transform(np.diag([-1,1,-1,1]))
    assert not fits([head,foot,key,ring])


def test_rock():
    for a in np.linspace(.3,.48,25):
        parts = list(table(0,a))
        pin = next(m for r,m in parts if r=='axle')
        for r,m in parts:
            if r in ('journal','saddle'):
                radii = np.linalg.norm(m.vertices[:,:2],axis=1)
                assert min(radii)*np.cos(np.pi/24)>pin.extents[0]/2
                assert np.count_nonzero(np.isclose(radii,.12))==48
        assert all(m.bounds[0,2]>=-1.1 and m.bounds[1,2]<=1.1 for r,m in parts
                   if r in ('rim','grizzly','mesh','saddle'))


def test_amphitheatre():
    c = Counter(r for r,m in builder('roros_sieve')())
    assert c['journal']==c['wedge']==210 and c['axle']==105
    assert c['grizzly']==1785 and c['mesh']==3675 and c['kawara']==13440
