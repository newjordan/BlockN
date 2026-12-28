from collections import Counter
from itertools import islice
import numpy as np
import pytest
from core.architecture.zaanseveld import gang
from core.architecture.timber_monuments import builder


def fits(parts):
    shell,key,rail = parts
    y = shell.bounds[:,1].mean()
    hole = shell.vertices[[4,5,6,7,12,13,14,15]]
    def same(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    if not same(rail.bounds[:,1],[1.2,9]) or not same(key.bounds[:,1],y+np.array([-.54,.54])):
        return False
    if not same(rail.bounds[:,2],key.bounds[:,2]) or not same(rail.bounds[1,0],key.bounds[0,0]):
        return False
    if not same([hole[:,2].min(),hole[:,2].max()],rail.bounds[:,2]):
        return False
    for v in (hole,key.vertices):
        if not same(v[v[:,0]>2.3,0]-.1*(v[v[:,0]>2.3,1]-y),2.4):
            return False
    return same(hole[:,0].min(),rail.bounds[0,0]) and 1.74<=y<=8.46


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('d',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(i,d):
    groups = list(islice(gang(.4),23))
    parts = [next(m for k,m in groups if k==role and m.centroid[0]>0) for role in ('shoe','gib','race')]
    assert fits(parts)
    parts[i].apply_translation(.025*d)
    assert not fits(parts)


def test_stroke():
    for angle in np.linspace(0,2*np.pi,73):
        parts = list(islice(gang(angle),23))
        yoke,pin = [m for _,m in parts[:2]]
        hole = yoke.vertices[4:8]
        assert np.allclose(pin.bounds[:,1],[hole[:,1].min(),hole[:,1].max()])
        assert hole[:,0].min()<pin.bounds[0,0]<pin.bounds[1,0]<hole[:,0].max()
        shoes,keys,rails = [[m for k,m in parts if k==role] for role in ('shoe','gib','race')]
        assert len(shoes)==len(keys)==4
        for j,(shoe,key) in enumerate(zip(shoes,keys)):
            meshes = [shoe,key,rails[j//2].copy()]
            if j<2:
                for m in meshes:
                    m.apply_scale([-1,1,1])
            assert fits(meshes)
            assert shoe.volume==pytest.approx(.7*(.92-.58*.44))
            assert shoe.bounds[:,1].mean()==pytest.approx(pin.bounds[:,1].mean()-4.6*(j%2))


def test_basin():
    c = Counter(k for k,m in builder('zaanseveld')())
    assert c['shoe']==c['gib']==36 and c['race']==18
    assert c['yoke']==c['journal']==9 and c['blade']==135 and c['tooth']==5130
    assert c['head']==3 and c['stock']==6 and sum(c.values())==33773
