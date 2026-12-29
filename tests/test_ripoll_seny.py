from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.ripoll_seny import sling
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    tie,king,left,right = parts
    def contact(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,key in [(-1,left),(1,right)]:
        for x,z in product((-.21,.21),(.32,.52)):
            for m in (tie,king,key):
                contact(m,(x,0,s*z))
            for m in (king,key):
                contact(m,(x,-.28+s*x*draft,s*z))
            for m in (king,tie):
                contact(m,(x,.88,s*z))
            contact(key,(x/.21*.46,0,s*z))


@pytest.mark.parametrize('draft',[.04,.09,.16])
def test_sling(draft):
    parts = [m for _,m in sling(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        26*.92*.88+9.12*.92*1.52+2*(.61*.42**2+.28*.2*(1.48-.42)))


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in sling()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_rotunda():
    counts = Counter()
    kings = []
    for role,m in builder('ripoll_seny')():
        counts[role] += 1
        if role=='king':
            kings.append(m.bounds.mean(0)[[0,2]])
        if role=='bronze':
            assert m.is_volume and m.bounds[1,1]==pytest.approx(10)
    assert counts['cotter']==counts['rafter']==48
    assert counts['tie']==len(kings)==24
    assert counts['bronze']==counts['clapper']==18
    assert counts['clay']+counts['rust']+counts['ochre']==24*(24*14+28*22+14*6+7*3)
    np.testing.assert_allclose(np.linalg.norm(kings,axis=1),21)
    np.testing.assert_allclose(np.linalg.norm(kings-np.roll(kings,1,axis=0),axis=1),42*np.sin(np.pi/24))
