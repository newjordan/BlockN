from collections import Counter
import numpy as np
import pytest
from core.architecture.iimori import splice, ramp, TOP, K
from core.architecture.timber_monuments import builder


def registered(parts):
    for j,z in enumerate((-12.48,-11.52)):
        key = parts[j+2]
        for leaf,sign in zip(parts,(-1,1)):
            x,y,d = leaf.vertices.T
            corners = leaf.vertices[(abs(d-z)<.13)&(abs(x)<.15)&(abs(y+.35-sign*.14)<1e-6)]
            face = key.vertices[sign*(key.vertices[:,1]+.35)>0]
            if len(corners)!=4 or not all(np.min(np.linalg.norm(face-p,axis=1))<1e-7 for p in corners):
                return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in splice()]
    assert registered(parts)
    parts[index].apply_translation(.025*axis)
    assert not registered(parts)


def test_stock():
    parts = [m for _,m in splice()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.44*.7*6.7)


def test_unbroken_walk():
    last = np.full(20,1.2)
    levels = []
    for i in range(72):
        boards = [m for r,m in ramp(i) if r=='board']
        levels.append(last.min())
        for j,(a,b) in enumerate([(-1,-.2),(-.2,.2),(.2,1)]):
            x,y,z = np.vstack([m.vertices for m in boards[10*j:10*j+10]]).T
            start,end = [y[np.isclose(x/(-K*z),u)].reshape(10,4) for u in (a,b)]
            assert np.allclose(np.sort(start)[:,2:].flatten(),last)
            last = np.sort(end)[:,2:].flatten()
    assert np.allclose(last,TOP)
    assert min(np.array(levels[8:])-levels[:-8])-.86>2.4


def test_tower():
    c = Counter(r for r,m in builder('iimori')())
    assert c['key']==432 and c['toe']==c['heel']==216
    assert c['board']==6504 and c['threshold']==3 and c['kawara']==16416
