from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.terengganu_awan import shoe, pitch
from core.architecture.timber_monuments import builder


def fit(parts,w):
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for c,pin in zip((-1.8,1.8),parts[2:]):
        for a,b in product((-1,1),repeat=2):
            for m in parts[:2]:
                corner(m,c+a*w,5.5,b*.14)
                corner(m,c+a*.45,5.5,b*.21)
                for y in (5.17,5.35):
                    corner(m,c+a*.09,y,b*.14)
                    corner(pin,c+a*.09,y,b*.51)


@pytest.mark.parametrize('w',[.18,.24,.32])
def test_stock(w):
    parts = [m for _,m in shoe(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(5.4*(.8*.7+.28*.42)+2*.32*.18**2)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in shoe()]
    parts[i].apply_translation(np.eye(3)[k]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.24)


def test_hips_and_courts():
    seams = Counter(tuple(p) for role,m in pitch(18,12,14.2,4) if role in ('ash','tar','belian')
                    for p in m.vertices.round(6))
    assert Counter(seams.values())=={1:8,2:192,4:702}
    counts = Counter(role for role,_ in builder('terengganu_awan')())
    assert counts['shoe']==48 and counts['pin']==96 and counts['lace']==48*72
    assert counts['tread']==120 and counts['rib']==11*4*2*20
