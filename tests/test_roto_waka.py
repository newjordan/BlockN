from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.roto_waka import saddle
from core.architecture.timber_monuments import builder


def fit(parts,w):
    for idx,(y,z) in enumerate(((18.45,-.4),(18.95,.4))):
        for a,b in product((-w,w),repeat=2):
            t = z+b
            for part,xs in zip([*parts[:3],parts[3+idx]],
                    [(-.95,-.55,.55,.95),(.34*t,.55),(-.55,.34*t),(-1.2,1.2)],strict=True):
                for x in xs:
                    assert np.linalg.norm(part.vertices-[x,y+a,t],axis=1).min()<1e-9


@pytest.mark.parametrize('w',[.06,.11,.18])
def test_scarf(w):
    parts = [m for _,m in saddle(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    expected = 1.9*1.8+.8*1.4*1.8+8*1.1*1.4+2*.5*(2*w)**2
    assert sum(m.volume for m in parts)==pytest.approx(expected)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in saddle()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.11)


def test_roto():
    counts = Counter()
    for role,m in builder('roto_waka')():
        counts[role]+=1
        if role=='heke':
            foot = m.vertices[np.abs(m.vertices[:,0])<=1,1]
            assert foot.min()==pytest.approx(19.4)
            assert np.isclose(foot,19.4).sum()==4
    assert counts['heke']==66 and counts['fork']==counts['pou']==8
    assert counts['thatch']+counts['reed']==4352
    assert counts['rib']==8*17*24
