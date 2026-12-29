from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bamileke_nda import portal, T
from core.architecture.timber_monuments import builder


def register(parts):
    for j,c in enumerate((-1.65,1.65)):
        for t,d in enumerate((-.2,.2)):
            key = parts[2+3*j+t]
            for x,y,z in product([c+d-.07,c+d+.07],[8.4,8.6],[-.24,.24]):
                for m in (parts[0],parts[1+3*j]):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
                assert key.bounds[:,0]==pytest.approx([c+d-.07,c+d+.07])
                assert key.bounds[:,1]==pytest.approx([8.4,8.6])
                assert key.bounds[:,2]==pytest.approx([-.78,.68])


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_dislocation(i,d):
    parts = [m for _,m in portal()]
    parts[i].apply_translation(np.eye(3)[d]*.05)
    with pytest.raises(AssertionError):
        register(parts)


def test_portal():
    parts = [m for _,m in portal()]
    register(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(14+20*T+4*.14*.2*.46)


def test_court():
    counts = Counter()
    for role,m in builder('bamileke_nda')():
        counts[role]+=1
        if role=='shoe':
            _,y,_ = m.vertices.T
            assert min(abs(min(y)-9*s) for s in (.83,1,1.7))<1e-9
        m.apply_translation(-m.vertices[0].copy())
    assert counts['mast']==10 and counts['shoe']==counts['head']==120
    assert counts['jamb']==240 and counts['lock']==480
    assert counts['rib']==720 and sum(counts[k] for k in ('reed','straw','honey','umber'))==28800
