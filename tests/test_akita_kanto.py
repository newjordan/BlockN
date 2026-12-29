from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.akita_kanto import extension, standard, members
from core.architecture.timber_monuments import builder


def fit(parts):
    for s,culm in zip((-1,1),parts):
        for y,r in product((.5,.7),(.18,.22)):
            for i in range(24):
                a = i*np.pi/12
                point = [r*np.cos(a),s*y,-r*np.sin(a)]
                for m in (culm,parts[2+i//12]):
                    assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    for y,m in zip((-.84,.76),parts[4:]):
        assert np.allclose(m.bounds,[[-.37,y,-.37],[.37,y+.08,.37]])


@pytest.mark.parametrize('i,k',list(product(range(6),range(3))))
def test_damage(i,k):
    parts = [m for _,m in extension()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in extension()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    area = 12*np.sin(np.pi/12)
    assert sum(m.volume for m in parts)==pytest.approx(area*(23*(.22**2-.12**2)+
        2*(.33**2-.22**2)+.16*(.37**2-.33**2)))
    for h in (-.32,.32):
        for i in (0,2,12,14):
            a = i*np.pi/12
            p = [.33*np.cos(a),h,-.33*np.sin(a)]
            for m in parts[2:4]:
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('angle',np.linspace(-.19,.19,21))
def test_balance(angle):
    parts = dict(standard(21,angle))
    axis = np.array([-np.sin(angle),np.cos(angle),0])
    for role,ends in [('root',[0,7]),('tip',[7,28])]:
        v = parts[role].vertices@axis
        assert np.allclose([v.min(),v.max()],ends)
    assert parts['bearing'].vertices[:,2].max()<parts['axle'].bounds[1,2]
    assert .26 < .27*np.cos(np.pi/24)


def test_precinct():
    assert builder('akita_kanto') is members
    c = Counter(r for r,_ in members())
    assert c['axle']==c['shell']==c['lid']==63
    assert c['bearing']==c['binding']==126
    assert c['red']+c['paper']==3024 and c['hashira']==272
    assert c['kawara']>20000
