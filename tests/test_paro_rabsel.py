from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.paro_rabsel import corbel
from core.architecture.timber_monuments import builder


def check(parts,flare):
    for j in range(2):
        for sign,z,depth in product((-1,1),(-1-.65*j,1),(0,.16)):
            p = [sign*(.1+(flare if depth else 0)),.4*(j+1)-depth,z]
            for m in parts[j:j+2]:
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = [m for _,m in corbel()]
    parts[i].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.07)


@pytest.mark.parametrize('flare',[.04,.07,.12])
def test_interlock(flare):
    parts = [m for _,m in corbel(flare)]
    check(parts,flare)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.64*.4*(2+2.65+3.3))


def test_monastery():
    c = Counter(role for role,m in builder('paro_rabsel')())
    assert c['root']==c['reach']==c['beak']==448
    assert c['mat']==840 and c['step']==400
    assert c['slate']+c['rust']+c['tile']==12960
