from collections import Counter
import numpy as np
import pytest
from core.architecture import nohden
from core.architecture.timber_monuments import builder


def seated(parts):
    sole,front,back,tongue,key,pad = parts
    for leaf in (front,back,tongue):
        if not np.isclose(leaf.bounds[0,1],sole.bounds[1,1]):
            return False
        for x,y,z in leaf.vertices[[4,5,6,7,12,13,14,15]]:
            a,b = key.bounds[:,2]
            low,high = key.vertices.reshape(4,2,3).transpose(1,0,2)
            if not np.any(np.all(np.isclose(low+(high-low)*(z-a)/(b-a),[x,y,z]),axis=1)):
                return False
    return np.isclose(tongue.bounds[1,1],pad.bounds[0,1])


@pytest.mark.parametrize('index',range(6))
def test_damage(index):
    parts = [m for _,m in nohden.shoe()]
    assert seated(parts)
    parts[index].apply_translation([0,.025,0])
    assert not seated(parts)


@pytest.mark.parametrize('angle',np.linspace(0,np.pi,13))
def test_exchange(angle):
    stock = list(nohden.turn(nohden.rotor(),angle))
    gold = np.mean([m.vertices.mean(0) for r,m in stock if r=='gold'],axis=0)
    assert np.allclose(gold,[-.0425*np.sin(angle),5.6,-.0425*np.cos(angle)])
    for r,m in stock:
        if r=='race':
            assert np.allclose(m.bounds[:,1],[1.8,2.2])
            assert np.allclose(np.unique(np.round(np.linalg.norm(m.vertices[:,[0,2]],axis=1),6)),
                               np.array([7,9])/np.cos(np.pi/48))


def test_bowl():
    stock = list(builder('nohden')())
    c = Counter(r for r,m in stock)
    assert c['pad']==c['draw']==24 and c['race']==c['spoke']==48
    assert c['tatami']==19*18*4 and c['stilt']==864
    for r,m in stock:
        if r=='pad':
            radii = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
            assert min(radii)>7.1 and max(radii)<9 and m.bounds[1,1]==pytest.approx(1.8)
