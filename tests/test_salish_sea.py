from collections import Counter
import numpy as np
import pytest
from core.architecture.salish_sea import saddle,braid
from core.architecture.timber_monuments import builder


def seated(parts):
    c,l,r,b,a,d = [m.bounds for m in parts]
    return np.allclose([c.mean(0),l[1],r[0],b.mean(0),a[1],d[0]],
                       [[0,-.4,0],[0,.94,.55],[0,0,-.55],[0,.68,0],
                        [.84,1.17,-.22],[-.84,-.89,.22]]) and np.allclose(
        [l[0,0],r[1,0],b[0,1],a[0,1],d[1,1]],[-.75,.75,.28,c[0,1]-.09,b[1,1]+.09])


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,delta):
    parts = [m for _,m in saddle()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_slots_and_loops():
    c,l,r,b,a,d = [m for _,m in saddle()]
    assert c.euler_number==-6 and a.euler_number==d.euler_number==0
    assert np.isclose(c.volume+4*.09*.16*.8,3*.8*1.2)
    assert np.isclose(l.volume+r.volume+.8*.66*1.1,1.5*.94*1.1)
    for loop in (a,d):
        for x in (-.84,-.75,.75,.84):
            for z in loop.bounds[:,2]:
                assert np.isclose(c.vertices[:,[0,2]],[x,z]).all(1).sum()==2


@pytest.mark.parametrize('h',[25,36])
def test_interlace(h):
    pairs = list(zip(braid(-1,h),braid(1,h)))
    for strand in zip(*pairs):
        for (_,m),(_,n) in zip(strand,strand[1:]):
            assert np.allclose(m.vertices[4:],n.vertices[:4])
    for (_,a),(_,b) in pairs:
        # At both ends of each linear segment the same separating axis holds.
        v = b.vertices[[0,4],1:]-a.vertices[[0,4],1:]
        assert ((v.min(0)>[.56,.38]) | (v.max(0)<[-.56,-.38])).any()


def test_palace():
    counts = Counter(r for r,m in builder('salish_sea')())
    assert counts['crown']==69 and counts['binding']==counts['pillar']==138
    assert counts['ochre']==counts['cedar']==69*96
    assert counts['thwart']==18*13 and counts['shake']+counts['trim']==69*432
