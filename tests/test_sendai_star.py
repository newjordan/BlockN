from collections import Counter
import numpy as np
import pytest
from core.architecture.sendai_star import spar
from core.architecture.timber_monuments import builder


def locked(parts):
    case,slide,*keys = parts
    if not np.allclose(case.bounds,[[5,-.45,-.45],[9,.45,.45]]):
        return False
    if not np.allclose(slide.bounds[:,1:],[[-.25,-.25],[.25,.25]]):
        return False
    for key,x,s in zip(keys,[7,8],[-1,1]):
        if not np.allclose(key.bounds.mean(0),[x,0,-.005*s]):
            return False
        for stock in (slide,case):
            for dx in (-.1,.1):
                for y in (-.09,.09):
                    for z in (-.25,.25):
                        if not np.isclose(stock.vertices,[x+dx,y,z]).all(1).any():
                            return False
    return True


@pytest.mark.parametrize('stop',range(3))
@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(stop,part,shift):
    parts = [m for _,m in spar(stop)]
    assert locked(parts)
    parts[part].apply_translation(shift)
    assert not locked(parts)


def test_stock():
    case,slide,a,b = [m for _,m in spar(0)]
    assert np.isclose(case.volume,4*(.9**2-.5**2)-2*.2*.18*.4)
    assert np.isclose(slide.volume,8*.25-5*.2*.18*.5)
    for m in (a,b):
        assert np.isclose(m.volume,.34*.3*.12+.2*.18*1.03)
    with pytest.raises(ValueError):
        list(spar(.5))


def test_courts():
    c = Counter(r for r,m in builder('sendai_star')())
    assert c['shinbashira']==7 and c['case']==c['slide']==c['cord']==120
    assert c['key']==240 and c['post']==480 and c['kawara']==34560
