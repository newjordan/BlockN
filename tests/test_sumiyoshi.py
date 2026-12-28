import numpy as np
import pytest
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def parts():
    return [(r,m.bounds) for r,m in builder('sumiyoshi')() if r not in ('bark','cypress')]


def test_crossed_cheeks(parts):
    cheeks = [b for r,b in parts if r=='chigi' and np.isclose(b[0,1],13.68)]
    def paired(stock):
        return len(stock)==16 and all(np.isclose(a[0,2],b[1,2]) and
                                     np.allclose(a[:,:2],b[:,:2])
                                     for a,b in zip(stock[1::2],stock[::2]))
    assert paired(cheeks)
    cheeks[3] = cheeks[3] + [0,0,.06]
    assert not paired(cheeks)


def test_billets(parts):
    ridges = [b for r,b in parts if r=='ridge']
    def loaded(stock):
        return all(sum(np.isclose(b[0,1],p[1,1]) and p[0,2]<b[0,2]<p[1,2]
                       and b[0,0]<p[0,0]<p[1,0]<b[1,0] for b in stock)==10 for p in ridges)
    logs = [b for r,b in parts if r=='billet']
    assert len(ridges)==4 and loaded(logs) and not loaded(logs[1:])


def test_bridge(parts):
    steps = [b for r,b in parts if r=='tread' and b[0,2]<-17]
    def walk(stock):
        return np.allclose(np.diff([b[0,2] for b in stock]),.4) and max(abs(np.diff(
            [1]+[b[1,1] for b in stock]+[1])))<.27
    assert len(steps)==60 and walk(steps) and not walk(steps[:30]+steps[31:])


def test_bents(parts):
    caps = [b for r,b in parts if r=='cap']
    def carried(stock):
        return all(sum(np.isclose(p[1,1],c[0,1]) and c[0,2]<p[:,2].mean()<c[1,2]
                       for p in stock)==3 for c in caps)
    piles = [b for r,b in parts if r=='pile']
    assert len(caps)==7 and carried(piles) and not carried(piles[1:])
