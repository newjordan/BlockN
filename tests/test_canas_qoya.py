from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture import canas_qoya as bridge
from core.architecture.timber_monuments import builder


def fit(parts,w):
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for j,m in enumerate(parts[:2]):
        s = 2*j-1
        for z,a,b in product(bridge.LINES,(-1,1),(-1,1)):
            corner(m,.08*a,s*.025,z+.075*b)
        for i,a,b in product(range(5),(-1,1),(-1,1)):
            z = .45*(i-2)+b*w/2
            corner(m,a*w/2,s*.12,z)
            corner(parts[i+2],a*w/2,.12 if j else -.15,z)


@pytest.mark.parametrize('w',[.025,.04,.06])
def test_stock(w):
    parts = [m for _,m in bridge.shoe(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    for jaw in parts[:2]:
        assert jaw.euler_number==-8
        assert jaw.volume==pytest.approx(.16*(2*.12-4*.15*.025)-5*w*w*.12)
    assert sum(m.volume for m in parts[2:])==pytest.approx(5*w*w*.27)


@pytest.mark.parametrize('i,k',list(product(range(7),range(3))))
def test_slipped_shoe(i,k):
    parts = [m for _,m in bridge.shoe()]
    parts[i].apply_translation(.01*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.04)


def test_braid():
    ends = {}
    for i in range(90):
        centers = []
        for role,m in bridge.braid(i,0,0):
            assert m.volume==pytest.approx(.4*.05**2)
            v = m.vertices.copy()
            v[:,1] -= bridge.bed(v[:,0])
            rings = np.array([v[v[:,0]==u,1:].mean(0) for u in np.unique(v[:,0])])
            if i:
                np.testing.assert_allclose(rings[0],ends[role],atol=1e-10)
            ends[role] = rings[-1]
            if i%6==5:
                assert rings[-1,1]==pytest.approx((bridge.DYES.index(role)-1)*.05)
            centers.append(rings)
        # Each linear interval keeps one separating axis for each strand pair.
        for j in range(3):
            d = centers[j]-centers[j-1]
            for a,b in zip(d,d[1:]):
                assert np.any((a*b>0)&(np.minimum(abs(a),abs(b))>=.05-1e-10))


def test_crossing():
    assert builder('canas_qoya') is bridge.members
    count = Counter(role for role,_ in bridge.members())
    assert count['sole']==count['cap']==91 and count['drift']==455
    assert count['web']==360 and count['runner']==720 and count['post']==44
    assert count['rush']+count['mat']==900
    assert bridge.bed(-18)==bridge.bed(18)==bridge.bed(0)+4
