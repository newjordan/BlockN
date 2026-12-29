from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.maramures_funie import splice, R
from core.architecture.timber_monuments import builder


def fit(parts,d):
    fork,tongue,*keys = parts
    def hit(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,y,z in product((-.17,.17),(6,8),(-.4,.4)):
        for m in (fork,tongue):
            hit(m,x,y,z)
    for s,key in zip((-1,1),keys):
        for x,z in product((-.4,-.17,.17,.4),(-.11,.11)):
            a = 7+s*.5
            for m in ([fork] if abs(x)==.4 else [fork,tongue]):
                hit(m,x,a-.1,z)
                hit(m,x,a+.1+s*d*x,z)
            for tip in (-.66,.66):
                hit(key,tip,a-.1,z)
                hit(key,tip,a+.1+s*d*tip,z)


@pytest.mark.parametrize('d',[.01,.06,.1])
def test_splice(d):
    parts = [m for _,m in splice(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.8**2*15+2*.52*.2*.22)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in splice()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.06)


def test_hill():
    counts = Counter()
    for role,m in builder('maramures_funie')():
        counts[role] += 1
        if role=='fork':
            y = m.bounds[0,1]
            row = round(y/4)
            x,z = m.bounds.mean(0)[[0,2]]
            center = round(x/19)*19
            scale = 1.35 if not center else .74+.1*row
            assert np.hypot(x-center,z-24*row-3)==pytest.approx(R*scale)
            assert m.bounds[1,1]==pytest.approx(y+8*scale)
    assert counts['fork']==counts['tongue']==counts['deck']==56
    assert counts['drift']==112 and counts['rib']==5376
    assert counts['tread']==40 and counts['spire']==7
    assert counts["eave"]==112 and counts["crown"]==56
