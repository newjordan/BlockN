from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.kuortane_kruunu import AXES, crossing
from core.architecture.timber_monuments import builder


def fit(parts,w):
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,x in enumerate(AXES):
        for k,z in enumerate(AXES):
            lower,upper,key = parts[6*k],parts[6*i+1],parts[6*i+2+k]
            for a,b in product((-1,1),repeat=2):
                for m in (lower,upper):
                    for d in (.15,.15+w):
                        for y in (15.75,16.12):
                            corner(m,x+a*d,y,z+b*.15)
                for y in (14.75,16.5):
                    corner(key,x+a*.15,y,z+b*.15)


@pytest.mark.parametrize('w',[.16,.22,.32])
def test_grillage(w):
    parts = [m for _,m in crossing(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(8*56*1.5**2-16*1.5**3+16*.25*.3**2)


@pytest.mark.parametrize('i,k',list(product(range(24),range(3))))
def test_displaced(i,k):
    parts = [m for _,m in crossing()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.22)


def test_vaults():
    counts = Counter()
    seams = Counter()
    for role,m in builder('kuortane_kruunu')():
        counts[role] += 1
        if role in ('tar','ash','slate') and m.vertices[:,1].min()>16:
            seams.update(map(tuple,m.vertices.round(6)))
    assert counts['cross']==18 and counts['seat']==864 and counts['cap']==16
    assert counts['apron']==9*8*16
    assert Counter(seams.values())=={2:9*128*4,4:9*128*15*2}
