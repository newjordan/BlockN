from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kanda_matsuri import members, yoke, shrine
from core.architecture.timber_monuments import builder


def seated(parts,draw):
    assert len(parts)==5
    X,Y,Z = parts[0].vertices.T
    for i,s in enumerate((-1,1)):
        pendant,key = parts[1+2*i:3+2*i]
        x,y,z = pendant.vertices.T
        for a,b in product((-1,1),repeat=2):
            assert np.allclose(sorted(Y[np.isclose(X,2*s+.32*a)&np.isclose(Z,.24*b)]),[5.5,6.3])
            edge = np.isclose(x,2*s+.32*a)&np.isclose(z,.24*b)
            assert np.allclose([min(y[edge]),max(y[edge])],[1,6.94])
            slot = np.isclose(x,2*s+.13*a)&np.isclose(z,.24*b)&(y>=6.3)&(y<6.9)
            assert np.allclose(sorted(y[slot]),[6.3,6.6+.16*s*.24*b])
            u,v,w = key.vertices.T
            corner = np.isclose(u,2*s+.13*a)&np.isclose(w,.8*b+s*draw)
            assert np.allclose(sorted(v[corner]),[6.3,6.6+.16*s*.8*b])
            assert np.all(v<=6.6+.16*s*w+1e-9)


@pytest.mark.parametrize('draw',np.linspace(0,1.1,23))
def test_tusks(draw):
    p = [m for _,m in yoke(draw)]
    seated(p,draw)
    assert all(m.is_volume for m in p)
    assert p[0].volume==pytest.approx(.8*(12*.9-2*.64*.48))
    for m in p[1::2]:
        assert m.volume==pytest.approx(.48*(.64*5.94-.42*.5-.26*.3))


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_shift(i,k):
    p = [m for _,m in yoke()]
    p[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises((AssertionError,ValueError)):
        seated(p,0)


def test_threading():
    parts = list(shrine(1))
    for role,m in parts:
        if role!='pole':
            continue
        lo,hi = m.bounds
        sockets = [q for r,q in parts if r=='pendant' and abs(q.centroid[0]-m.centroid[0])<.01]
        assert len(sockets)==2
        for q in sockets:
            for x,y in product((lo[0],hi[0]),(lo[1],hi[1])):
                u,v,w = q.vertices.T
                zs = w[np.isclose(u,x)&np.isclose(v,y)]
                assert len(zs)==2 and lo[2]<min(zs)<max(zs)<hi[2]


def test_palace():
    assert builder('kanda_matsuri') is members
    c = Counter(r for r,_ in members())
    assert c['pendant']==c['tusk']==84 and c['pole']==c['crosshead']==42
    assert c['ishi']==588 and c['tread']==760
    assert c['kawara']==21680 and c['taruki']==12880
