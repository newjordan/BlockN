from collections import Counter
import numpy as np
import pytest
from core.architecture.okayama import stitch, crib
from core.architecture.timber_monuments import builder


def fit(parts):
    for sign,stock in zip((-1,1),parts):
        for x in (0,sign*.3):
            for z in (-1,1):
                for y in (0,.4):
                    p = [x,y,z*(.1+abs(x)/3)]
                    for m in (stock,parts[2]):
                        if not np.any(np.all(np.isclose(m.vertices,p),axis=1)):
                            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(3))
def test_damage(index,axis):
    parts = [m for _,m in stitch()]
    assert fit(parts)
    parts[index].apply_translation(axis*.035)
    assert not fit(parts)


def test_crib():
    stock = list(crib())
    for i in range(15):
        layer = [m for r,m in stock if np.isclose(m.bounds[0,1],i*.4-1)]
        assert len(layer)==11
        assert all(abs(m.vertices[:,2]).max()<=4 for m in layer)
        assert sum(m.volume for m in layer)==pytest.approx(4*8*.4)
        assert layer[0].bounds[0,0]==pytest.approx(-1.36 if i%2 else -2)
        assert layer[2].volume==pytest.approx(.6*.3*.4)


def test_river():
    c = Counter(r for r,m in builder('okayama')())
    assert c['butterfly']==270 and c['girder']==72 and c['post']==50
    assert c['shinbashira']==2 and c['tread']==164 and c['kawara']>8000
