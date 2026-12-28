import numpy as np
import pytest
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def stock():
    parts = {}
    for role,m in builder('naha')():
        parts.setdefault(role,[]).append(m)
    return parts


def test_folding_wedges(stock):
    drives = [m.vertices.copy() for m in stock['drive']]
    def fitted():
        for m,d in zip(stock['heel'],drives):
            common = np.linalg.norm(m.vertices[:,None]-d,axis=2)<1e-8
            if common.sum()!=4:
                return False
        return len(drives)==len(stock['heel'])==64
    assert fitted()
    drives[13][:,0] += .05
    assert not fitted()


def test_bearing(stock):
    runners = [m.bounds for m in stock['runner']]
    def seated():
        for m in stock['bearer']:
            a,b = m.bounds
            if sum(a[0]<u[0]<v[0]<b[0] and u[2]<a[2]<b[2]<v[2] and
                   np.isclose(v[1]-.06*v[2],a[1]-.06*a[2]) for u,v in runners)!=2:
                return False
        return len(stock['bearer'])==32
    assert seated()
    runners.pop()
    assert not seated()


def test_launch_portals(stock):
    # Measure in the inclined launch frame; world AABBs include uphill rail ends.
    def bounds(m):
        v = m.vertices.copy()
        v[:,1] -= .06*v[:,2]
        return v.min(0),v.max(0)
    boxes = np.array([bounds(m) for role,ms in stock.items() if role not in
        ('sea', 'frame','strake','wale','stem','crest') for m in ms])
    # Wide hull begins at keel head; below it only the 5.2 m bearer passes.
    def clear():
        return all(not np.any(np.all((boxes[:,0]<[x+w,9.5,-18.5]) &
            (boxes[:,1]>[x-w,h,-22]),axis=1)) for x in (-6,6) for w,h in [(4,1.44),(2.61,.53)])
    assert clear()
    boxes[0] = [[5,2,-20],[7,3,-19]]
    assert not clear()
