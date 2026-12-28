from collections import Counter
from itertools import combinations
import numpy as np
import pytest
from core.architecture.hakata import yoke
from core.architecture.timber_monuments import builder


def clear(parts):
    boxes = [m.bounds for m in parts]
    return all(min(np.minimum(a[1],b[1])-np.maximum(a[0],b[0]))<1e-9
               for a,b in combinations(boxes,2))


@pytest.mark.parametrize('piece',range(15))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.025)
def test_damage(piece,delta):
    parts = [m for _,m in yoke()]
    def seated():
        bounds = np.array([m.bounds for m in parts])
        return np.allclose(bounds.mean((0,1)),[0,1,0]) and clear(parts) and np.allclose([bounds[:,0].min(0),bounds[:,1].max(0)],
                                             [[-.48,.46,-5],[.48,1.54,5]])
    assert seated()
    parts[piece].apply_translation(delta)
    assert not seated()


def test_release():
    for pin in np.linspace(0,.9,31):
        assert clear([m for _,m in yoke(pin)])
    for d in np.linspace(0,5.5,56):
        assert clear([m for _,m in yoke(.9,d)])
    with pytest.raises(ValueError):
        list(yoke(.659,.01))
    parts = [m.apply_translation([0,0,-.01]) if role=='pole' else m for role,m in yoke(.659)]
    assert not clear(parts)
    assert sum(m.volume for role,m in yoke() if role=='pole')==pytest.approx(.36**2*10-.36*.1**2)


def test_procession():
    c = Counter(role for role,_ in builder('hakata')())
    assert c['mast']==7 and c['drift']==28 and c['hanger']==224
    assert c['board']==24*27 and c['kawara']>14000
