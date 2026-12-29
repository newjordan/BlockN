from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hue_long import tier, truss, pitch
from core.architecture.timber_monuments import builder


def register(parts):
    for j,c in enumerate((-4,4)):
        jack,plug = parts[1+2*j:3+2*j]
        for y,w in [(10.3,.45),(11,.27)]:
            for x in (c-w,c+w):
                for m,zs in [(parts[0],[-.65,-.39,.39]),(jack,[-.39,.39]),(plug,[-.65,-.39])]:
                    for z in zs:
                        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_shift(i,d):
    parts = [m for _,m in tier(9.6,11,(-4,4))]
    parts[i].apply_translation(np.eye(3)[d]*.05)
    with pytest.raises(AssertionError):
        register(parts)


def test_stock():
    parts = [m for _,m in tier(9.6,11,(-4,4))]
    register(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(19.2*1.3+2*1.2*.78*2)


def test_bearings():
    for role,m in truss():
        if role=='shoe':
            x = m.bounds[:,0].mean()
            assert m.bounds[:,1]==pytest.approx([{0:16,4:14,9:11}[abs(round(x))],pitch(x)-.32])


def test_precinct():
    counts = Counter()
    for role,m in builder('hue_long')():
        counts[role]+=1
        m.apply_translation(-m.vertices[0].copy())
    assert counts['tie']==190 and counts['jack']==counts['plug']==285
    assert counts['shoe']==475 and counts['bench']==110 and counts['pearl']==5
    assert sum(counts[k] for k in ('ochre','amber','sun'))==17640
