from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sibiu_roata import hub, members, TURN, T
from core.architecture.timber_monuments import builder
from trimesh.transformations import rotation_matrix


def parts(draw=.14):
    return [m for _,m in hub(draw)]


def fit(meshes):
    nave,beam,key = meshes
    for y in (-.25,.25):
        for x,z in product((-.18,.18),(2,3)):
            for m in (nave,beam):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
        for x,z in product((-.1,.1),(1.77-.14*y,2)):
            assert np.linalg.norm(beam.vertices-[x,y,z],axis=1).min()<1e-9
    for x,end in product((-.1,.1),(-.81,.81)):
        for z in (1.77-.14*end,2):
            assert np.linalg.norm(key.vertices-[x,end,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,axis',list(product(range(3),repeat=2)))
def test_damage(i,axis):
    meshes = parts()
    meshes[i].apply_translation(.015*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(meshes)


def test_reverse():
    with pytest.raises(AssertionError):
        fit(parts()[:2]+parts(-.14)[2:])


def test_stock():
    meshes = parts()
    fit(meshes)
    nave,beam,key = meshes
    assert all(m.is_volume and m.body_count==1 for m in meshes)
    assert nave.volume==pytest.approx(5*T*1.2-.36*.5)
    assert beam.volume+key.volume*.5/1.62==pytest.approx(.66*.8*9.5+.36*.5*1.58)


@pytest.mark.parametrize('i',range(16))
def test_mitres(i):
    a,b = [parts()[0].apply_transform(rotation_matrix(j*TURN,[0,1,0])) for j in (i,(i+1)%16)]
    common = set(map(tuple,a.vertices.round(8))) & set(map(tuple,b.vertices.round(8)))
    assert len(common)==8


def test_guild():
    assert builder('sibiu_roata') is members
    count = Counter(role for role,_ in members())
    assert count['draw']==count['spoke']==count['nave']==80
    assert count['axle']==60 and count['ray']==960 and count['king']==80
    assert count['clay']+count['ember']+count['copper']==29760
