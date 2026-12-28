from collections import Counter
import numpy as np
import pytest
from core.architecture.sencha import table
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('index',[-6,0,6])
def test_rolling(index):
    parts = list(table(index))
    tracks = [m for r,m in parts if r=='track']
    shoes = [m for r,m in parts if r=='rocker']
    def seated():
        for m,t in zip(shoes,tracks,strict=True):
            v = m.vertices[np.isclose(m.vertices[:,1],t.bounds[1,1])]
            if len(v)!=2 or not np.allclose(v[:,0],-.06*index) or m.bounds[0,1]<.24-1e-9:
                return False
        return True
    assert seated()
    shoes[0].apply_translation([.04,0,0])
    assert not seated()


def test_keys():
    parts = list(table(0))
    bored = [m for r,m in parts if r in ('fork','stretcher')]
    pins = [m for r,m in parts if r=='drawpin']
    def fits(pin,m):
        return (pin.bounds[0,0]<m.bounds[0,0]<m.bounds[1,0]<pin.bounds[1,0] and
                all(np.isclose(m.vertices[:,1:],p).all(1).any() for p in pin.vertices[:,1:]))
    def locked():
        return all(sum(fits(pin,m) for pin in pins)==1-m.euler_number//2 for m in bored)
    assert locked() and len(bored)==5 and bored[-1].euler_number==-2
    pins[0].apply_translation([.11,0,0])
    assert not locked()
    pins.pop(0)
    assert not locked()


def test_estate():
    c = Counter(r for r,m in builder('sencha')())
    assert (c['drawpin'],c['tips'],c['vat'],c['leaf'])==(30,1296,144,95)
    assert c.total()>10000
