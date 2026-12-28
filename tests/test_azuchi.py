import numpy as np
import pytest
from core.architecture import azuchi
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def stock():
    assert builder('azuchi') is azuchi.members
    return [(r,m.bounds) for r,m in azuchi.members() if r not in ('taruki','kawara')]


def test_lightwell(stock):
    def clear(parts):
        return not any(np.all(b[0]<[1,29,1]) and np.all(b[1]>[-1,3,-1]) for _,b in parts)
    assert clear(stock)
    assert not clear(stock+[('board',np.array([[-8,14.88,-8],[8,15,8]]))])


def test_stair_chain(stock):
    steps = [b for r,b in stock if r=='tread']
    def connected(parts):
        return np.allclose(np.diff([3]+[b[1,1] for b in parts]),.2)
    assert len(steps)==100 and connected(steps)
    assert not connected(steps[:64]+steps[65:])


def test_gallery_bearings(stock):
    caps = [b for r,b in stock if r in ('sleeper','keta')]
    def supported(beams):
        return all(sum(np.isclose(c[1,1],b[0,1]) and c[0,0]<=b[0,0] and c[1,0]>=b[1,0]
                       and b[0,2]<c[:,2].mean()<b[1,2] for c in beams)>=2
                   for r,b in stock if r=='trimmer')
    assert supported(caps)
    assert not supported(caps[:1]+caps[4:])


def test_octagon(stock):
    shoes = [b for r,b in stock if r=='shoe']
    posts = [b for r,b in stock if r=='hashira' and b[0,1]>23]
    def seated(bases):
        return all(any(np.isclose(s[1,1],p[0,1]) and np.all(s[0,::2]<=p[0,::2])
                       and np.all(s[1,::2]>=p[1,::2]) for s in bases) for p in posts)
    assert len(posts)==32 and seated(shoes) and not seated(shoes[1:])
