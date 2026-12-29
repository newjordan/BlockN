from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.inari_valo import saddle, turn, chord, N
from core.architecture.timber_monuments import builder


def fit(parts,w):
    for name,depth in [('fork',.62),('blade',.23),('drift',1)]:
        v = parts[name].vertices
        for a,b,z in product([-w,w],[-w,w],[-depth,depth]):
            q = 1+.22*z
            assert np.linalg.norm(v-[28+(a-b)*q,26+(a+b)*q,z],axis=1).min()<1e-9
        if name!='drift':
            for a,b,z in product([-.5,.5],[-.5,.5],[-.23,.23]):
                assert np.linalg.norm(v-[28+a-b,26+a+b,z],axis=1).min()<1e-9
            assert v[:,1].min()==pytest.approx(10)


@pytest.mark.parametrize('w',[.12,.19,.26])
def test_saddle(w):
    parts = dict(saddle(w))
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts.values())
    def pin(d):
        return 16*w*w*(d+.22**2*d**3/3)
    assert sum(m.volume for m in parts.values())==pytest.approx(2*37*1.24-5*.78+pin(1)-pin(.62))


@pytest.mark.parametrize('role,d',list(product(dict(saddle()),range(3))))
def test_damage(role,d):
    parts = dict(saddle())
    parts[role].apply_translation(np.eye(3)[d]*.12)
    with pytest.raises(AssertionError):
        fit(parts,.19)


def test_rings():
    for a,b in [(8,26),(30,48)]:
        for i in range(N):
            m = chord(a,b,0,.22,True)
            left = turn(m.copy(),i+.5).vertices[m.vertices[:,2]>0]
            right = turn(m.copy(),(i+1)%N+.5).vertices[m.vertices[:,2]<0]
            for p in left:
                assert np.linalg.norm(right-p,axis=1).min()<1e-9


def test_assembly():
    counts = Counter(r for r,m in builder('inari_valo')())
    assert all(counts[k]==48 for k in dict(saddle()))
    assert counts['seat']==920 and counts['ring']==96 and counts['lining']==1728
