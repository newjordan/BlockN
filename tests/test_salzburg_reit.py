from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.salzburg_reit import members, scarf, rib, N
from core.architecture.timber_monuments import builder


def check(parts):
    heel,nose,dog = parts
    for s,d in product((-1,1),repeat=2):
        for m,y in ((heel,-.08),(nose,.08)):
            corner = [s*.07*(1+d*.12),y,d*.14]
            assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-9
            at_face = dog.section([0,0,1],[0,0,d*.14])
            assert np.linalg.norm(at_face.vertices-corner,axis=1).min()<1e-8
        for x,h in ((-.48,-.08),(-.28,-.08),(.28,.08),(.48,.08)):
            for m in (heel,nose):
                assert np.linalg.norm(m.vertices-[x,h,d*.14],axis=1).min()<1e-9


@pytest.mark.parametrize('rise,k',list(product((12,18),range(8))))
def test_diamond_closure(rise,k):
    # Both incoming hands from adjacent stations must terminate at the same node.
    for i in range(N):
        ends = []
        for j,h in ((i,1),(i+1,-1)):
            L,t = rib(j,k,h,rise)
            ends.append(t[:3,3]+L/2*t[:3,0])
            if k<7:
                l,u = rib(i,k+1,h,rise)
                np.testing.assert_allclose(ends[-1],u[:3,3]-l/2*u[:3,0],atol=1e-10)
        np.testing.assert_allclose(*ends,atol=1e-10)
    parts = [m for _,m in scarf(L)]
    check(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(L*.42*.28+.18*.14*.16)


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_shift(i,d):
    parts = [m for _,m in scarf(3)]
    parts[i].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts)


def test_backwards_dog():
    with pytest.raises(AssertionError):
        check([m for _,m in scarf(3,-.12)])


def test_academy():
    assert builder('salzburg_reit') is members
    counts = Counter(r.removeprefix('study') for r,_ in members())
    assert counts['heel']==counts['nose']==counts['dog']==3200
    assert counts['post']==400 and counts['baluster']==2000 and counts['tread']==220
