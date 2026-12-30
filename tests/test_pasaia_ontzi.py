from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.pasaia_ontzi import scarf
from core.architecture.timber_monuments import builder


def fit(parts,w):
    heel,bill,key = parts
    for z in (-.5,.5):
        for m in (heel,bill):
            for x,y in [(-1.5,.24),(-.9,.4),(-.9,.8),(.9,.4),(.9,.8),(1.5,.96)]:
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
        for d,y in product((-1,1),(.4,.8)):
            p = [d*w*(1+.3*z),y,z]
            m = heel if d<0 else bill
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
            ends = key.vertices[(key.vertices[:,0]*d>0)&np.isclose(key.vertices[:,1],y)]
            assert len(ends)==2
            a,b = ends
            assert np.allclose(a+(b-a)*(z-a[2])/(b[2]-a[2]),p)


@pytest.mark.parametrize('w',[.12,.18,.25])
def test_splice(w):
    parts = [m for _,m in scarf(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(14.4+.64*.4*2*w)


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(np.eye(3)[k]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.18)


def test_dock():
    counts = Counter()
    for role,m in builder('pasaia_ontzi')():
        counts[role] += 1
        if role=='strop':
            assert m.euler_number==0 and m.is_volume
            assert np.unique(m.vertices[:,1])==pytest.approx([.37,.5,17.2,17.33])
        if role=='bearer':
            assert m.bounds[:,1]==pytest.approx([.5,1.3])
        if role=='keel':
            assert m.bounds[0,1]==pytest.approx(1.3)
    assert counts['strop']==32 and counts['draw']==12 and counts['bearer']==8
    assert counts['keel']==1 and counts['rib']==2400
