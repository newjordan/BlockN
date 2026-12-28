from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.noto import fulcrum, lift
from core.architecture.timber_monuments import builder


def fits(parts):
    left,right,shaft,k1,k2,lever = parts
    def has(m,p):
        return np.linalg.norm(m.vertices-p,axis=1).min()<1e-7
    for s,f,k in [(-1,left,k1),(1,right,k2)]:
        for a,b,c in product((-1,1),repeat=3):
            if not has(f,[s*.46+a*.14,b*.1,c*.1]):
                return False
            x = s*.64+a*.04
            if not has(shaft,[x,b*.1,c*.05]) or not has(k,[x,b*.29,c*.05]):
                return False
    x,y,z = lever.vertices.T
    bore = np.hypot(y,z)
    return np.allclose(abs(x),.28) and np.isclose(bore,.145).sum()==64


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in fulcrum(.2)]
    assert fits(parts)
    parts[index].apply_translation(axis*.025)
    assert not fits(parts)


def test_stroke():
    assert .145*np.cos(np.pi/32) > np.sqrt(2)*.1
    heights = []
    for angle in np.linspace(-.38,.38,39):
        parts = [m for _,m in lift(angle)]
        assert fits(parts[:6])
        heights.append(parts[-1].bounds[0,1]+3.4)
    assert -.35 < min(heights) < -.17 and max(heights)>2.9
    assert np.all(np.diff(heights)>0)
    with pytest.raises(ValueError):
        list(lift(.39))


def test_works():
    c = Counter(r for r,m in builder('noto')())
    assert c['brine']==c['key']==60
    assert c['lever']==c['shaft']==c['tub']==30
    assert c['pillar']==120 and c['kawara']==11520 and c['salt']==3840
