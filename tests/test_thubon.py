from collections import Counter
import numpy as np
import pytest
from core.architecture.thubon import rib, shoe
from core.architecture.timber_monuments import builder


def fitted(parts):
    drift,left,jaw1,heel1,right,jaw2,heel2,sole = parts
    if not np.allclose(sole.bounds,[[-1,-1.4,-.5],[1,-1,.5]]):
        return False
    for s,tail,jaw,heel in [(-1,left,jaw1,heel1),(1,right,jaw2,heel2)]:
        if not np.allclose(heel.bounds,[[min(s,0),0,-.5],[max(s,0),1,.5]]):
            return False
        for z in (-.5,.5):
            for y in (-1,0):
                for a,b,x in [(tail,jaw,s*(.46-.24*y)),(tail,drift,s*(.16+.08*z))]:
                    for m in (a,b):
                        if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                            return False
    return True


@pytest.mark.parametrize('i',range(8))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(i,delta):
    parts = [m for _,m in shoe()]
    assert fitted(parts)
    parts[i].apply_translation(delta)
    assert not fitted(parts)


def test_lock():
    parts = [m for _,m in shoe()]
    assert sum(m.volume for m in parts)==pytest.approx(4.8)
    parts[0].apply_transform(np.diag([-1,1,-1,1]))
    assert not fitted(parts)


def test_spring_to_spring():
    arches = [m.vertices for r,m in rib() if r=='arch']
    for x,a,b in zip(range(-15,16),arches,arches[1:]):
        assert np.allclose(a[a[:,0]==x],b[b[:,0]==x])
    for i,(r,m) in enumerate((r,m) for r,m in rib() if r=='web'):
        if i>=32:
            break
        a = arches[i]
        x,y,_ = m.vertices[m.vertices[:,1]<8].T
        assert np.allclose(y,np.interp(x,[i-16,i-15],[a[:4,1].max(),a[4:,1].max()]))


def test_crossing():
    c = Counter(r for r,_ in builder('thubon')())
    assert c['arch']==480 and c['drift']==30 and c['web']==510
    assert c['pier']==24 and c['silk']==360 and c['kawara']==6*4*384+3*18*(36*6+32*9)
