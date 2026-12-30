from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.andong_byeolsin import saddle
from core.architecture.timber_monuments import builder


def fit(parts,d):
    arm,*caps = parts
    for side,cap in zip((-1,1),caps):
        for x,s in product((-.32,.32),(-1,1)):
            p = [x,.45,2*side+s*.25]
            for m in (arm,cap):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9
            lip = [x,.6,2*side+s*(.25+.15*d)]
            assert np.linalg.norm(arm.vertices-lip,axis=1).min()<1e-9
            opposite = [x,.9,2*side+s*(.25+.45*d)]
            assert np.linalg.norm(cap.vertices-opposite,axis=1).min()<1e-9


@pytest.mark.parametrize('d',[0,.12,.25])
def test_beds(d):
    parts = [m for _,m in saddle(2.5,d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    cut = .64*(.15*(.5+.15*d)+.3*(.5-.3*d))
    assert sum(m.volume for m in parts)==pytest.approx(.64*.6*5+2*(3.3*.75*(.5+.15*d)-cut))


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in saddle(2.5)]
    parts[i].apply_translation(np.eye(3)[k]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_theatre():
    counts = Counter()
    for role,m in builder('andong_byeolsin')():
        counts[role] += 1
        if role=='loop':
            assert m.euler_number==0 and m.is_volume
            assert np.unique(m.vertices[:,1])==pytest.approx([8.4,8.55,13.5,13.65])
        if role=='runner':
            assert m.bounds[:,1]==pytest.approx([8.55,9])
        if role=='rib':
            assert m.bounds[0,1]==pytest.approx(9)
    assert counts['loop']==34 and counts['cap']==204 and counts['wing']==102
    assert counts['nose']==11 and counts['seat']==224 and counts['gold']==528
