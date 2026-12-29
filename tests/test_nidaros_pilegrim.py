from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nidaros_pilegrim import members, scissors, arm
from core.architecture.timber_monuments import builder


def check(parts,draw):
    assert len(parts)==6
    for i,s in enumerate((1,-1)):
        fork,leg,pin = parts[3*i:3*i+3]
        for m,r in ((fork,.5),(leg,.24),(pin,.72)):
            x,y,z = m.vertices.T
            for a,b in product((-1,1),repeat=2):
                edge = np.isclose(s*x,-6+.1*a)&np.isclose(y,16+s*x+.1*b)
                assert np.allclose(sorted(s*z[edge]),np.array([-r,-.24,.24,r] if m is fork else [-r,0,r] if m is leg else [-r,r])+(draw if m is pin else 0))
        x,y,z = leg.vertices.T
        for a,b in product((-1,1),repeat=2):
            edge = np.isclose(x,.4*a)&np.isclose(y,16+s*x+.4*b)
            assert np.allclose(sorted(s*z[edge]),[-.24,0,.24])
        # Remaining half of the lap is on the back face only.
        u,v,w = leg.triangles_center.T
        assert np.all(s*w[abs(u)<.399]<=1e-8)


@pytest.mark.parametrize('draw',np.linspace(0,1.25,26))
def test_draw(draw):
    p = [m for _,m in scissors(draw)]
    check(p,draw)
    assert all(m.is_volume for m in p)
    for m in p[1::3]:
        assert m.volume==pytest.approx((9.6*.8-.2**2-.8*.4)*.48)


@pytest.mark.parametrize('i,k',list(product(range(6),range(3))))
def test_damage(i,k):
    p = [m for _,m in scissors()]
    p[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises((AssertionError,ValueError)):
        check(p,0)


def test_bearing():
    parts = list(arm(12))
    for leg,principal in zip([m for r,m in parts if r=='leg'],[m for r,m in parts if r=='principal'][::-1]):
        x,y,z = leg.vertices.T
        assert max(y+abs(x))==pytest.approx(22.4)
        u,v,w = principal.vertices.T
        assert min(v+abs(u))==pytest.approx(22.4)
        assert min(z)<min(w)<max(w)<max(z)


def test_court():
    assert builder('nidaros_pilegrim') is members
    c = Counter(r for r,_ in members())
    assert c['fork']==c['pin']==c['leg']==c['principal']==220
    assert c['spire']==140 and c['shingle']+c['slate']==28160+13*48
    assert c['mast']==240
