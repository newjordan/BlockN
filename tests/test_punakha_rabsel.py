from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.punakha_rabsel import bracket, trefoil
from core.architecture.timber_monuments import builder


def fit(parts,f):
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,h in enumerate((.4,.8)):
        for s,z in product((-1,1),(.32,.52)):
            for d in (0,.04,.12,.16):
                for m in parts[i:i+2]:
                    hit(m,(s*(.11+f*d/.16),h+d,z))
                if d in (.04,.12):
                    hit(parts[i+3],(s*.41,h+d,z))
                    hit(parts[i+1],(s*.32,h+d,z))


@pytest.mark.parametrize('f',[.02,.05,.09])
def test_sliding_tails(f):
    parts = [m for _,m in bracket(f)]
    fit(parts,f)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    empty = 2*.6*.16*(.22+f)
    proud = 2*.18*.08*.2
    assert sum(m.volume for m in parts)==pytest.approx(.64*.4*(2.7+3.3+3.9)-empty+proud)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in bracket()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.05)


def test_three_lobes():
    for _,m in trefoil():
        x,y,_ = m.vertices.T
        low = [y[x==u].min() for u in np.unique(x)]
        assert sum(a<b>c for a,b,c in zip(low,low[1:],low[2:]))==3


def test_terraces():
    counts = Counter()
    beds = set()
    for role,m in builder('punakha_rabsel')():
        counts[role] += 1
        if role=='snout':
            x,y,z = m.bounds.mean(0)
            beds.add((round(y),round(max(abs(x),abs(z)))))
    assert beds=={(h+15*i,18-4*i) for i in range(3) for h in (6,11)}
    assert counts['root']==counts['slide']==counts['snout']==240
    assert counts['drift']==480 and counts['deck']==120*19+132
