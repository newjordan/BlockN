from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.andong_tal import fan, members, T, spin
from core.architecture.timber_monuments import builder


def fit(parts,lift):
    for m,levels in zip(parts,[[0,.24,.76,1],[.24,.76],[lift-.16,lift+1.2]]):
        x,y,z = m.vertices.T
        for s,d in product((-1,1),(0,1)):
            edge = np.isclose(x,s*.09)&np.isclose(z,.84+d*(.1+.08*(y-lift*(m is parts[2]))))
            assert edge.sum()==len(levels) and np.allclose(sorted(y[edge]),levels)


@pytest.mark.parametrize('lift',np.linspace(0,1.2,25))
def test_draw(lift):
    parts = [m for _,m in fan(lift=lift)]
    fit(parts,lift)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts[:2])==pytest.approx(T*(1.24**2-.5**2)+.64*.8*(14-1.24)-.18*.14)
    assert parts[2].volume==pytest.approx(.18*1.36*(.1+.08*.52))
    x,y,z = parts[2].vertices.T
    assert np.all(z<=.94+.08*y+1e-9)


@pytest.mark.parametrize('i,k',list(product(range(3),range(3))))
def test_damage(i,k):
    p = [m for _,m in fan()]
    p[i].apply_translation(.025*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(p,0)


def test_octagon():
    socket = next(fan())[1]
    def seam(m,s):
        x,y,z = m.vertices.T
        return sorted(map(tuple,m.vertices[np.isclose(x,s*T*z)].round(7)))
    a = seam(socket,1)
    b = socket.copy().apply_transform(spin(np.pi/4))
    assert len(a)==20 and set(a)<=set(map(tuple,b.vertices.round(7)))


def test_courts():
    assert builder('andong_tal') is members
    c = Counter(role for role,_ in members())
    assert c['arm']==c['key']==c['socket']==112
    assert c['mask']==672 and c['mast']==336 and c['bench']==192
    assert c['kawara']==26880 and c['rafter']==13440
