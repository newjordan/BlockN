from collections import Counter
from itertools import islice, product
import numpy as np
import pytest
from core.architecture.krumlov import chariot, scene
from core.architecture.timber_monuments import builder


def fitted(parts):
    for mesh,x,z in zip(parts,(.08,.08,.08),(.5,.15,.63)):
        points = set(map(tuple,mesh.vertices.round(6)))
        if not set(product((-x,x),(1.71,1.87),(-z,z))) <= points:
            return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('delta',.02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    joint = [m for _,m in islice(chariot(20),3)]
    assert fitted(joint)
    joint[part].apply_translation(delta)
    assert not fitted(joint)


def test_heel():
    joint = [m for _,m in islice(chariot(20),3)]
    assert sum(m.volume for m in joint)==pytest.approx(1.6+.38*.3*(20-1.4-.5)+.16**2*.26)


@pytest.mark.parametrize('travel',[0,3,6])
def test_exchange(travel):
    for n in range(10):
        stock = list(scene(n,travel))
        lines = [m for r,m in stock if r=='line']
        assert sum(m.volume for m in lines)==pytest.approx(16*np.sin(np.pi/8)/2*.035**2*(84+48*1.6*np.sin(np.pi/48)),rel=.01)
        for r,m in stock:
            if r=='cleat':
                x,y,z = m.bounds.mean(0)
                assert abs(x)==pytest.approx(11-.72*n+travel+.58)
                assert any(np.all(l.bounds[0]<[x,y,np.sign(z)*.8]) and np.all(l.bounds[1]>[x,y,np.sign(z)*.8]) for l in lines)
            if r=='wheel':
                assert m.bounds[0,1]==pytest.approx(.9)
                assert max(abs(m.vertices[:,0]))<20


def test_theatre():
    c = Counter(r for r,m in builder('krumlov')())
    assert (c['bed'],c['wheel'],c['line'],c['copper'])==(20,80,500,53*175*2+4*32*7*7)
