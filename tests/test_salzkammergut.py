from collections import Counter
import numpy as np
import pytest
from core.architecture.salzkammergut import sling
from core.architecture.timber_monuments import builder


def fit(parts):
    pier,left,right,key = parts
    for brace,a,b in [(left,-.38,-.14),(right,.14,.38)]:
        for z in (a,b):
            for x in (-.5,.5):
                for y in (13,13.8):
                    for m in (pier,brace):
                        assert np.isclose(m.vertices,[x,y,z]).all(1).any()
            for x in (-.75,-.5):
                for y in (13.28,13.5+.14*z):
                    assert np.isclose(brace.vertices,[x,y,z]).all(1).any()
    np.testing.assert_allclose(key.bounds,[[-.75,13.28,-.8],[-.5,13.612,.8]])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in sling(19)]
    fit(parts)
    parts[part].apply_translation(.07*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    for h in (12,19):
        parts = [m for _,m in sling(h)]
        assert all(m.is_volume for m in parts)
        assert [m.euler_number for m in parts]==[-2,0,0,2]
        net = (h-.4)*1.04+.48*(1.35*.8+.75*5.2)+.25*.22*(1.6-.48)
        assert sum(m.volume for m in parts)==pytest.approx(net)
        for b in parts[1:3]:
            np.testing.assert_allclose(b.bounds[1,:2],[5.5,h])


def test_procession():
    c = Counter(r for r,_ in builder('salzkammergut')())
    assert c['key']==114 and c['sling']==228 and c['tie']==57
    assert c['rib']==570 and c['pew']==252 and c['pile']==437
    assert c['shake']+c['slate']==78*140*3
