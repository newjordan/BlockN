from collections import Counter
import numpy as np
import pytest
from core.architecture.takayama import bogie, portal
from core.architecture.timber_monuments import builder


def engaged(parts):
    wheel,axle,left,lt,right,rt,cap = parts
    x,y,z = axle.bounds.mean(0)
    if not np.allclose([y,z],[.54,0]) or not np.allclose(wheel.bounds.mean(0),[x,y,z]):
        return False
    for m,offset in [(wheel,0),(left,-.22),(right,.22)]:
        v = m.vertices
        bore = v[np.isclose(np.hypot(v[:,0]-x,v[:,1]-y),.082)]
        if len(bore)<96 or not np.allclose(bore.mean(0),[x,y,offset]):
            return False
    for toe,s in [(lt,-1),(rt,1)]:
        if not np.allclose(toe.bounds.mean(0),[x,.08,.115*s]):
            return False
    return np.allclose(cap.bounds.mean(0),[x,.92,0])


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('i',range(7))
def test_damage(i,axis):
    parts = [m for _,m in bogie(0)]
    assert engaged(parts)
    parts[i].apply_translation(axis*.025)
    assert not engaged(parts)


def test_stroke():
    for d in np.linspace(0,4,65):
        stock = list(portal(d))
        web,track = (m.bounds for _,m in stock[:2])
        for i,(role,m) in enumerate(stock):
            if role!='roller':
                continue
            parts = [p for _,p in stock[i:i+7]]
            assert engaged(parts)
            x = m.bounds.mean(0)[0]
            assert abs(x)+.32<track[1,0]
            assert np.linalg.norm(m.vertices[:,:2]-[x,.54],axis=1).max()==pytest.approx(.54-track[1,1])
            u,v = m.vertices[0,:2]-[x,.54]
            a = np.sign(x)*d/.28
            np.testing.assert_allclose([u*np.cos(a)-v*np.sin(a),u*np.sin(a)+v*np.cos(a)],
                                       next(bogie(0))[1].vertices[0,:2]-[0,.54],atol=1e-9)
            toe = parts[5].bounds
            assert web[1,2]<toe[0,2]<track[1,2]<toe[1,2]
            assert toe[1,1]<track[0,1]
            assert parts[4].bounds[1,1]==pytest.approx(parts[-1].bounds[0,1])
    with pytest.raises(ValueError):
        list(portal(4.1))


def test_exchange():
    c = Counter(role for role,_ in builder('takayama')())
    assert c['ridge']==c['canopy']==5
    assert c['roller']==c['axle']==c['wheel']==20
    assert c['toe']==c['cheek']==40 and c['door']==160
    assert c['kawara']==24*(5*(58+50)+3*(50+40)+40+32)+5*12*(8+11)
