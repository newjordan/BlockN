from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.elmina_iroko import spring, canoe
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for s,d in product((-1,1),repeat=2):
        for y in (5,5.7,6):
            for r in (.12,.42):
                x = s*(r+(t if y==5 else 0))
                for i in (0,1):
                    v = parts[i][1].vertices
                    assert np.linalg.norm(v-[x,y,d*.32],axis=1).min()<1e-8
                if r==.12:
                    for i,z in ((2,.88),(3,.32)):
                        if i==2 and y==6 or i==3 and y==5:
                            continue
                        v = parts[i][1].vertices
                        assert np.linalg.norm(v-[x,y,d*z],axis=1).min()<1e-8


@pytest.mark.parametrize('t',[.05,.09,.13])
def test_spring(t):
    parts = list(spring(t))
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(1.44*1.2*7+.56*.7*(.24+t))


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(spring())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_planking():
    rows = [[] for _ in range(16)]
    for role,m in canoe():
        if role=='keel':
            j = 0
        elif role not in ('stem','thwart','bolster'):
            rows[j].append(m.vertices)
            j += 1
    for row in rows:
        assert len(row)==48
        for a,b in zip(row,row[1:]):
            assert np.allclose(a[a[:,2]==a[:,2].max()],b[b[:,2]==b[:,2].min()])


def test_congress():
    c = Counter(r for r,m in builder('elmina_iroko')())
    assert c['pier']==c['heel']==c['key']==c['packer']==126
    assert c['rib']==2520 and c['purlin']==120
    assert c['stem']==36 and c['keel']==864 and c['way']==18
