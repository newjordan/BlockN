from collections import Counter
import numpy as np
import pytest
from core.architecture.matsue_cha import lattice, cassette
from core.architecture.timber_monuments import builder


def joint():
    stock = [m for _,m in lattice()]
    return [stock[4],stock[13],*stock[178:182]]


def fits(parts):
    lower,upper,*keys = parts
    for m,axis,w,y in ((lower,0,.14,.32),(upper,2,.1,0)):
        xyz = m.vertices
        near = xyz[abs(xyz[:,axis])<.5]
        if len(near)!=8 or not np.allclose(abs(near[:,axis]),w) or not np.allclose(abs(near[:,2-axis]),.1):
            return False
        if not np.allclose(sorted(near[:,1]),sorted([.16,y]*4)):
            return False
    for i,key in enumerate(keys):
        x,y,z = key.vertices.T
        if not np.allclose(abs(y-.24),.08) or not np.allclose(abs(z),.1):
            return False
        side = 1 if i<2 else -1
        if not np.allclose(sorted(x*side),sorted([.14 if i%2 else .1]*4+[.11,.13]*2)):
            return False
        if not np.allclose((x-.1*z)[np.isclose(abs(x),.11)|np.isclose(abs(x),.13)],side*.12):
            return False
    return True


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.015)
def test_damage(index,delta):
    parts = joint()
    assert fits(parts)
    parts[index].apply_translation(delta)
    assert not fits(parts)


def test_lattice():
    assert sum(m.volume for _,m in lattice())==pytest.approx((18*16.2*.2-81*.2**2)*.32)
    for h in np.linspace(0,1,51):
        mats = [m for _,m in cassette(h)]
        assert all((abs(m.vertices[:,[0,2]])<.9).all() for m in mats)
        assert mats[0].bounds[0,1]==pytest.approx(.32+h)
        assert sum(m.volume for m in mats)==pytest.approx(1.796**2*.12)
    with pytest.raises(ValueError):
        list(cassette(1.1))


def test_palace():
    c = Counter(role for role,m in builder('matsue_cha')())
    assert (c['tray'],c['rush'],c['kusabi'],c['deck'],c['pile'],c['bowl'])==(576,1152,1458,12,393,180)
