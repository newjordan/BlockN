from collections import Counter
import numpy as np
import pytest
from core.architecture import ogido
from core.architecture.timber_monuments import builder


def fitted(stock):
    post,tie,left,right,key = stock
    if not np.allclose([tie.bounds[0,2],left.bounds[1,2],right.bounds[1,2],key.bounds[1,2]],post.bounds[1,2]):
        return False
    if not np.allclose(tie.bounds.mean(0)[:2],post.vertices[4:8,:2].mean(0)):
        return False
    for face in post.vertices.reshape(2,8,3)[:,4:]:
        for i,m in enumerate([left,key,right]):
            ends = [m.vertices[m.vertices[:,2]==z,:2] for z in m.bounds[:,2]]
            u = (face[0,2]-m.bounds[0,2])/m.extents[2]
            if not 0<=u<=1+1e-10:
                return False
            section = ends[0]*(1-u)+ends[1]*u
            if not np.allclose([section[:,1].min(),section[:,1].max()],sorted(set(face[:,1]))):
                return False
            edge = face[:,0].min() if not i else last
            if not np.isclose(section[:,0].min(),edge):
                return False
            last = section[:,0].max()
        if not np.isclose(last,face[:,0].max()):
            return False
    return True


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    stock = [m for _,m in ogido.split(-6)]
    assert fitted(stock) and all(m.is_volume for m in stock)
    stock[part].apply_translation(np.eye(3)[axis]*.04)
    assert not fitted(stock)


def test_aisle():
    steps = [m for role,m in ogido.tribune() if role=='tread']
    assert np.allclose([m.bounds[1,1] for m in steps],np.arange(1,61)*.16)
    for a,b in zip(steps,steps[1:]):
        assert a.bounds[0,2]==pytest.approx(b.bounds[1,2])


def test_fan():
    c = Counter(role for role,m in builder('ogido')())
    assert c['receiver']==c['spreader']==20 and c['prong']==40
    assert c['mat']==c['straw']==1500 and c['stool']==1200
    assert c.total()>30000
