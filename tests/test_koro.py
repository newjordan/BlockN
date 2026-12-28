from collections import Counter
import numpy as np
import pytest
from core.architecture.koro import censer, bridge
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('n',[15,17])
def test_chain(n):
    rings = [m for r,m in censer(n) if r=='link']
    def taut():
        if len(rings)!=n:
            return False
        for i,m in enumerate(rings):
            if not np.allclose(m.extents, [.05,.33,.33] if i%2 else [.33,.33,.05]):
                return False
            if i and not np.allclose(rings[i-1].centroid-m.centroid,[0,.23,0]):
                return False
        return True
    assert taut() and all(m.is_volume and m.euler_number==0 for m in rings)
    rings[3].apply_translation([.08,0,0])
    assert not taut()
    rings[3].apply_translation([-.08,0,0])
    rings.pop()
    assert not taut()


def test_key():
    left,right,key,eye = [m for r,m in list(censer())[:4]]
    def locked():
        return (key.bounds[0,2]<left.bounds[0,2] and key.bounds[1,2]>right.bounds[1,2]
                and np.isclose(eye.bounds[1,1]-.05,key.bounds[1,1])
                and all(np.allclose(np.unique(np.abs(m.vertices[:,1])),[.04,.21]) and m.euler_number==0
                        for m in (left,right)))
    assert locked()
    key.apply_translation([0,0,.2])
    assert not locked()


def test_vault():
    ribs = [m for r,m in bridge() if r=='arch']
    def continuous():
        return all(np.allclose(a.vertices[a.vertices[:,2]==a.bounds[1,2]],
                               b.vertices[b.vertices[:,2]==b.bounds[0,2]])
                   for a,b in zip(ribs[:-4],ribs[4:]) if a.bounds[1,2]!=-12)
    assert len(ribs)==640 and continuous()
    ribs[62].apply_translation([0,-.1,0])
    assert not continuous()


def test_sanctuary():
    counts = Counter(r for r,m in builder('koro')())
    assert counts['bronze']==18 and counts['link']==290 and counts.total()>10000
