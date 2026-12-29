from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.pagaruyung_panen import bent
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for i,z in enumerate((-3,3)):
        for s,x,y in product((-1,1),(-.16,.16),(6,6.8)):
            key = parts[3+2*i+int(s>0)].vertices
            for d in (.6,.88+t*(y-6.4)):
                point = [x,y,z+s*d]
                for m in [parts[2]]+([parts[i]] if d==.6 else []):
                    assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-9
                edge = key[(key[:,0]==x)&((abs(key[:,2]-z)>.61)==(d!=.6))]
                assert len(edge)==2
                line = edge[edge[:,1].argsort()]
                assert np.linalg.norm(np.array([7.12-y,y-5.45])@line/1.67-point)<1e-9


@pytest.mark.parametrize('i,k',list(product(range(7),range(3))))
def test_damage(i,k):
    parts = [m for _,m in bent()]
    parts[i].apply_translation(np.eye(3)[k]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.1)


@pytest.mark.parametrize('t',[.04,.1,.16])
def test_stock(t):
    parts = [m for _,m in bent(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    extra = 1.67*(.28-.115*t)-.8*.28
    assert sum(m.volume for m in parts)==pytest.approx(2*13.5*1.16*1.2+7.6*.6*.8+4*.32*extra)


def test_panen():
    c = Counter(r for r,m in builder('pagaruyung_panen')())
    assert c['stilt']==c['pad']==48 and c['cotter']==96 and c['outrigger']==24
    assert c['bench']==960 and c['rung']==288 and c['spar']==3168
