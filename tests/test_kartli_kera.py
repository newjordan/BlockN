from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kartli_kera import course, skin
from core.architecture.timber_monuments import builder


def fit(parts,d):
    def at(i,p):
        assert np.linalg.norm(parts[i].vertices-p,axis=1).min()<1.e-8
    for k,(x,z) in enumerate(product((-14,14),repeat=2)):
        for s,t in product((-.2,.2),repeat=2):
            p = x+s,.4,z+t
            at(int(z>0),p)
            at(2+int(x>0),p)
            at(4+2*k+int(s>0),p)
            for i in (4+2*k,5+2*k):
                at(i,(x+d*s/.2,.4+2*s,z+t))


@pytest.mark.parametrize('d',[.03,.09,.18])
def test_stock(d):
    parts = [m for _,m in course(14,d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*(29.8-1.2)*1.2*.8)


@pytest.mark.parametrize('i,a',list(product(range(12),range(3))))
def test_damage(i,a):
    parts = [m for _,m in course(14)]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_hip_and_setback():
    for r in (14,9,3):
        tiles = list(skin(r))[1:]
        a = tiles[-1][1].vertices
        assert np.count_nonzero(np.isclose(a[:,0],a[:,2]))==4
        b = list(skin(r-.6))[-1][1].vertices
        assert np.allclose(sorted(a[a[:,1]==.8,2]),sorted(b[b[:,1]==0,2]))
        lower = list(course(r))[0][1].bounds
        upper = list(course(r-.6))[0][1].bounds
        assert lower[1,2]-upper[0,2]==pytest.approx(.6)


def test_congress():
    c = Counter(role for role,_ in builder('kartli_kera')())
    assert c['cap']==c['bed']==138
    assert c['slip']==c['drift']==276
    assert c['hearth']==120 and c['stair']==720 and c['ishi']==140
