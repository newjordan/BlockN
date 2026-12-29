from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kautokeino import tripod, weave
from core.architecture.timber_monuments import builder


def fit(parts,t):
    pin = parts[3][1]
    for z in (-1.17,1.17):
        for a,b in ((2,0),(-2,0),(0,2),(0,-2)):
            v = [a*t*(1+.18*z),18+b*t*(1+.18*z),z]
            assert np.linalg.norm(pin.vertices-v,axis=1).min()<1e-8
    for (_,m),lo,hi in zip(parts,[-.8,-.36,.36],[-.36,.36,.8]):
        for z in (lo,hi):
            for a,b in ((2,0),(-2,0),(0,2),(0,-2)):
                v = [a*t*(1+.18*z),18+b*t*(1+.18*z),z]
                assert np.linalg.norm(m.vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('t',[.13,.18,.22])
def test_stock(t):
    parts = list(tripod(t))
    fit(parts,t)
    for _,m in parts[:3]:
        for z in np.unique(m.vertices[:,2]):
            n = m.face_normals[(m.triangles[:,:,2]==z).all(1),2]
            assert not len(n) or np.all(n*n[0]>.999)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    def volume(r):
        return 16*t*t*(r+.18**2*r**3/3)
    assert sum(m.volume for _,m in parts)==pytest.approx(23*1.28*1.6+volume(1.17)-volume(.8))


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(tripod())
    parts[i][1].apply_translation(.05*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.18)


def test_wattle():
    for side in (-1,1):
        spans = [m.vertices for r,m in weave(side,-1) if r!='stake']
        courses = np.array(spans).reshape(80,12,2,8,3)
        assert np.allclose(courses[:,:,0,1::2],courses[:,:,1,::2])
        assert np.allclose(courses[:-1,:,1,1::2],courses[1:,:,0,::2])
        offset = courses[:,::2,0].mean(2)-courses[:,1::2,0].mean(2)
        assert np.allclose(np.linalg.norm(offset[:,:,[0,2]],axis=-1),.264)
        assert (np.sum(offset[1:]*offset[:-1],axis=-1)<0).all()


def test_nave():
    c = Counter(r for r,m in builder('kautokeino')())
    assert c['blade']==39 and c['drift']==13 and c['tine']==117
    assert c['stake']==486 and c['willow']==c['bark']==5760
    assert c['bench']==192 and c['spar']==208
