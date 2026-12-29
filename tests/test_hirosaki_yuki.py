from collections import Counter
import numpy as np
import pytest
from core.architecture.hirosaki_yuki import chord, soffit, bridge
from core.architecture.timber_monuments import builder


def fit(parts):
    for j,c in enumerate((-5,5)):
        for k,d in enumerate((-.4,.4)):
            pin = parts[3+2*j+k]
            np.testing.assert_allclose(pin.centroid,[c+d,soffit(c+d)+.27,0],atol=1e-8)
            for x in (c+d-.08,c+d+.08):
                for z in (-.1,.1):
                    for i,wood in enumerate(parts[j:j+2]):
                        v = wood.vertices
                        ys = v[np.isclose(v[:,[0,2]],[x,z]).all(1),1]
                        seam = .18 if d<0 else .36
                        np.testing.assert_allclose([ys.min(),ys.max()],soffit(x)+np.array([seam,.54] if i else [0,seam]))


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in chord()]
    fit(parts)
    parts[part].apply_translation(.06*np.eye(3)[axis])
    with pytest.raises((AssertionError,ValueError)):
        fit(parts)


def test_net_stock_and_seats():
    parts = [m for _,m in chord()]
    assert sum(m.volume for m in parts)==pytest.approx(26*.54*.48+4*.28*.16*.2)
    assert [m.euler_number for m in parts[:3]]==[-2,-6,-2]
    for r,m in bridge():
        if r=='drop':
            v = m.vertices[m.vertices[:,1]>9]
            np.testing.assert_allclose(v[:,1],soffit(v[:,0]))


def test_precinct():
    c = Counter(r for r,_ in builder('hirosaki_yuki')())
    assert c['mast']==5 and c['tread']==336 and c['deck']==416
    assert c['oak']==32 and c['heart']==8 and c['drop']==104
    assert c['kawara']>24000
