from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toba_bale import fork, crest
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for s,i in [(-1,2),(1,3)]:
        for x,d,z in product((-.68,-.32,.32,.68),(-1,1),(.2,.42)):
            p = [x,.45+d*(.11+s*t*x),s*z]
            for m in parts[:2 if abs(x)==.32 else 1]:
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9
            ends = parts[i].vertices
            line = ends[(ends[:,2]==s*z)&((ends[:,1]-.45)*d>0)]
            assert len(line)==2
            q = line[line[:,0].argsort()]
            assert np.linalg.norm(np.array([1-x,1+x])@q/2-p)<1e-9


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.04)


@pytest.mark.parametrize('t',[.02,.04,.06])
def test_stock(t):
    parts = [m for _,m in fork(taper=t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(9*1.36*1.2+2*.64*.22**2)


def test_bale():
    for z in range(-16,17,4):
        np.testing.assert_allclose(crest(z+np.linspace(-.6,.6,21)),crest(z))
    c = Counter(r for r,m in builder('toba_bale')())
    assert c['fork']==c['saddle']==45 and c['drift']==90 and c['spine']==40
    assert c['mat']==c['cushion']==450 and c['step']==80 and c['rib']==3400
