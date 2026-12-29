from collections import Counter
import numpy as np
import pytest
from core.architecture.dordrecht import cradle, bridge
from core.architecture.timber_monuments import builder


def fit(parts):
    bed,cap,left,right = parts
    for m in (bed,cap):
        x,y,z = m.vertices.T
        throat = (abs(x)<.5)&(abs(y)<.5)
        np.testing.assert_allclose(np.hypot(x,y)[throat],.36,atol=1e-10)
        np.testing.assert_allclose([z.min(),z.max()],[-.36,.36])
    for s,key in [(-1,left),(1,right)]:
        for x in (.71,.83):
            for z in (-.16,.16):
                for h in (.82,1+.16*z):
                    assert np.isclose(bed.vertices,[s*x,h,z]).all(1).any()
        x,y,z = key.vertices.T
        np.testing.assert_allclose(abs(x-.77*s),.06)
        np.testing.assert_allclose(abs(z),.61)
        np.testing.assert_allclose(y,np.where(y<.85,.82,1+.16*z))


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_displaced(index,axis):
    parts = [m for _,m in cradle()]
    fit(parts)
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in cradle()]
    assert all(m.is_volume for m in parts)
    assert [m.euler_number for m in parts]==[-2,-2,2,2]
    a = np.arctan(np.linspace(-1,1,13))
    assert min(.36*np.cos(np.diff(a)/2))>.354
    bore = 2*.36**2*np.sin(np.diff(a)).sum()
    stock = (2.2*1.62-bore)*.72 + 2*(.3*.32*.38+.12*.18*(1.22-.32))
    assert sum(m.volume for m in parts)==pytest.approx(stock)


def test_four_bar():
    for angle in range(71):
        rods,bolts = [],[]
        for r,m in bridge(angle):
            if r=='rod':
                rods.append(m.bounds)
            if r=='bolt':
                bolts.append(m.bounds.mean(0))
        for i,b in enumerate(rods):
            np.testing.assert_allclose(b[:,:2],np.array(bolts[2*i:2*i+2])[:,:2]+[[-.08,0],[.08,0]],atol=1e-10)
    with pytest.raises(ValueError):
        next(bridge(71))


def test_bourse():
    c = Counter(r for r,_ in builder('dordrecht')())
    assert c['journal']==c['cap']==c['bed']==20 and c['tusk']==40
    assert c['pantile']==34560 and c['desk']==160 and c['deck']==440
