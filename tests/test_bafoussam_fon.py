from collections import Counter
from itertools import product
import pytest
import numpy as np
from core.architecture.bafoussam_fon import frame,T
from core.architecture.timber_monuments import builder


def register(parts,p):
    for s,pin in zip((-1,1),parts[2:]):
        for d,y,z in product((-.075,.075),(8.42,8.58),(-.31,.31)):
            x = s*p+d
            for m in parts[:2]:
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
            assert np.allclose(pin.bounds,[[s*p-.075,8.42,-.82],[s*p+.075,8.58,.7]])


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in frame()]
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        register(parts,.37)


@pytest.mark.parametrize('p',[.29,.37,.46])
def test_stock(p):
    parts = [m for _,m in frame(p)]
    register(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 20*T*1.12 + 7*1.5*.92 + 2*(.28*.36*.62+.15*.16*.4)
    assert sum(m.volume for m in parts)==pytest.approx(stock)


def test_precinct():
    c = Counter(role for role,m in builder('bafoussam_fon')())
    assert c['iroko']==c['ring']==c['seat']==140
    assert c['pin']==280 and c['spar']==1120
    assert c['mat']==336 and c['throne']==7
