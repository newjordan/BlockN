from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chiloe_arco import scarf
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    inner,outer,key = parts
    def contact(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,z in product((-1,1),(-.36,.36)):
        for y in (18.32,18.7):
            for m in (inner,outer):
                contact(m,(s*.9,y,z))
            for m in (key,inner if s>0 else outer,inner if y==18.32 else outer):
                contact(m,(s*(.18+draft*z),y,z))


@pytest.mark.parametrize('draft',[.04,.1,.2])
def test_returns(draft):
    parts = [m for _,m in scarf(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(24*1.02*.72+.38*.36*.66)


@pytest.mark.parametrize('i,k',list(product(range(3),range(3))))
def test_damage(i,k):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.1)


def test_horseshoe():
    counts = Counter()
    keys = []
    for role,m in builder('chiloe_arco')():
        counts[role] += 1
        if role=='drift':
            keys.append(m.vertices.mean(0)[[0,2]])
        if role in ('inner','outer'):
            np.testing.assert_allclose(m.bounds[:,1],[10,19.02])
    assert counts['inner']==counts['outer']==len(keys)==33
    assert counts['seat']==128 and counts['landing']==20
    assert counts['lining']==32*27
    # Use the midpoint of the two end faces, not the mass centroid of a wedge.
    assert np.allclose(np.linalg.norm(keys,axis=1),28,atol=.001)
    np.testing.assert_allclose(np.linalg.norm(np.diff(keys,axis=0),axis=1),56*np.sin(np.pi/64),rtol=1e-5)
