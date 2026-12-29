from collections import Counter
from itertools import product
from math import pi, sin
import numpy as np
import pytest
from core.architecture.chiloe_trina import frame, HULLS, N
from core.architecture.timber_monuments import builder


def fit(parts,r,h,f):
    for s,j in ((-1,1),(1,3)):
        rib,cap,post = [parts[i][1] for i in (0,j,j+1)]
        for a,z in product((-1,1),(-.4,.4)):
            for w,y in ((.16,h),(.16+f,h-.6)):
                for m in (rib,cap):
                    assert np.linalg.norm(m.vertices-[s*r+a*w,y,z],axis=1).min()<1e-8
        np.testing.assert_allclose(post.bounds,[[s*r-.5,0,-.5],[s*r+.5,h-1,.5]])


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = list(frame())
    parts[i][1].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts,10,8,.12)


@pytest.mark.parametrize('f',[.04,.12,.2])
@pytest.mark.parametrize('hull',HULLS)
def test_dual_slide(f,hull):
    _,r,h,rise = hull
    parts = list(frame(r,h,rise,f))
    fit(parts,r,h,f)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    # Difference of two polygonal half ellipses, plus uncut caps and posts.
    area = N/2*sin(pi/N)*.9*(r+rise)
    assert sum(m.volume for _,m in parts)==pytest.approx(.8*(area+3.2)+2*(h-1))


def test_triple_vault():
    c = Counter(r for r,m in builder('chiloe_trina')())
    assert c['rib']==69 and c['socket']==138 and c['seat']==174
    assert c['kawara']==14766
