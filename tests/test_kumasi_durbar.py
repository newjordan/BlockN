from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kumasi_durbar import fork, facet
from core.architecture.timber_monuments import builder


def fit(parts,w):
    front,back,stem,bar = parts
    assert np.allclose(bar.bounds,[[-w,.6-w,-1.5],[w,.6+w,1.5]])
    for m,lo,hi in ((front,-1.2,-.32),(back,.32,1.2),(stem,-.32,.32)):
        x,y,z = m.vertices.T
        bore = (abs(x)<.25)&(y>.3)&(y<.9)
        assert bore.sum()==8
        assert np.allclose(abs(x[bore]),w) and np.allclose(abs(y[bore]-.6),w)
        assert np.allclose(sorted(z[bore]),[lo]*4+[hi]*4)
        if m is not stem:
            corner = np.isclose(abs(x),.32)&np.isclose(abs(z),.32)
            assert corner.sum()==8 and set(y[corner])=={0,.6-w,.6+w,1.2}
    assert np.allclose(stem.bounds,[[-.55,-2,-.55],[.55,1.2,.55]])


@pytest.mark.parametrize('w',[.07,.13,.18])
def test_locked(w):
    parts = [m for _,m in fork(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        2*1.1**2+1.2*2.4**2-2*.4*2*w*2.4+.6*(2*w)**2)


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.13)


def test_hip():
    for j in range(12):
        a = 1.2+.4*j
        left = facet(a,a+.4,5/6,1,3,.16)
        right = facet(a,a+.4,-1,-5/6,3,.16)
        v = right.vertices.copy()
        v[:,[0,2]] = v[:,[2,0]]*[-1,1]
        assert (np.linalg.norm(left.vertices[:,None]-v,axis=2)<1e-7).sum()==4


def test_durbar():
    counts = Counter(role for role,_ in builder('kumasi_durbar')())
    assert counts['jaw']==50 and counts['bar']==25
    assert counts['strut']==100 and counts['rib']==900 and counts['seat']==456
