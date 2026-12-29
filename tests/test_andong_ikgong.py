from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.andong_ikgong import capital
from core.architecture.timber_monuments import builder


def fit(parts,rake):
    fork,wing,*drifts = parts
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,t in product((-1,1),repeat=2):
        for m in (fork,wing):
            hit(m,(s*.18,0,t*.38))
        for sign,pin in zip((-1,1),drifts):
            for y in (.27,.41):
                for x in (s*.18,s*.38):
                    p = (x,y+sign*rake*x,sign*.2+t*.07)
                    hit(pin,p)
                    hit(fork,p)
                    if abs(x)<.2:
                        hit(wing,p)


@pytest.mark.parametrize('rake',[.08,.18,.28])
def test_interlock(rake):
    parts = [m for _,m in capital(rake)]
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[0].volume==pytest.approx(.76**2*.5+.4*(.76*.68-2*.14**2))
    area = 1.34*.68+1.12*.68*(1+.36)/2+.5*.68*.36
    assert parts[1].volume==pytest.approx(.36*(area-2*.14**2))
    for m in parts[2:]:
        assert m.volume==pytest.approx(1.06*.14**2)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in capital()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.18)


def test_courts():
    counts = Counter()
    steps = []
    for role,m in builder('andong_ikgong')():
        counts[role] += 1
        if role=='step':
            np.testing.assert_allclose(m.bounds[:,0],[14,20])
            steps.append(m.bounds[1,1])
        if role=='wing':
            x,y,z = m.centroid
            if abs(x)>20:
                assert 21<abs(x)<22 or 30<abs(x)<31
    np.testing.assert_allclose(steps,np.arange(1,81)*.2)
    assert counts['fork']==counts['wing']==126
    assert counts['drift']==252 and counts['tread']==102
    assert counts['kawara']+counts['cap']==30240
