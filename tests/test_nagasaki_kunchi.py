from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nagasaki_kunchi import members,vertebra,dragon
from core.architecture.timber_monuments import builder


def check(parts,yaw,pitch):
    c,s = np.cos(yaw),np.sin(yaw)
    forward = np.array([c,0,-s])
    up = np.array([0,1,0])
    assert np.allclose(parts[0].centroid,0)
    for offset,axis,heading in [(1,up,[-1,0,0]),(6,np.array([s,0,c]),forward*np.cos(pitch)+up*np.sin(pitch))]:
        for i,side in enumerate((-1,1)):
            pin,eye = parts[offset+i*2:offset+i*2+2]
            for m,levels,radius,count in [(pin,(.2,.57),.115,16),(eye,(.33,.49),.12,32)]:
                for h in levels:
                    delta = m.vertices-side*h*axis
                    ring = delta[np.isclose(delta@axis,0)&np.isclose(np.linalg.norm(delta,axis=1),radius)]
                    assert len(ring)==count and np.allclose(ring.mean(0),0)
            assert np.isclose((eye.vertices@heading).max(),.83)
        assert np.allclose(parts[offset+4].centroid,.945*np.array(heading))


@pytest.mark.parametrize('a,b',list(product(range(-20,21,5),range(-15,16,5))))
def test_gimbal(a,b):
    angles = np.radians([a,b])
    parts = [m for _,m in vertebra(*angles)]
    check(parts,*angles)
    assert all(m.is_volume for m in parts)


@pytest.mark.parametrize('i,d',list(product(range(11),range(3))))
def test_damage(i,d):
    parts = [m for _,m in vertebra(.32,.18)]
    parts[i].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.32,.18)


def test_ring_closure():
    stock = list(dragon())
    heels = [m for r,m in stock if r=='heel']
    for i,m in enumerate(m for r,m in stock if r=='spine'):
        for j in (2*i+1,(2*i+2)%36):
            d = np.linalg.norm(heels[j].centroid-m.centroid)
            assert d==pytest.approx(9*np.sin(np.pi/18)-.945)


def test_courts():
    assert builder('nagasaki_kunchi') is members
    n = Counter(r for r,_ in members())
    assert n['heart']==n['spine']==126 and n['journal']==504
    assert n['tread']==5376 and n['kawara']==20160 and n['rafter']==10080
