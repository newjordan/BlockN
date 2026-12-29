from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.luzern_reuss import arch, saddle
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for j in range(3):
        a,b = parts[2*j:2*j+2]
        for z in (-.55,.55):
            for x,h in [(-1.4,.2),(-.86,.4),(.86,.6),(1.4,.6)]:
                for m in (a,b):
                    seat(m,[x*(-1)**j,-3+.8*j+h,z])
        for k,m in enumerate((a,b)):
            for i,s,t in product(range(3),(-1,1),(-1,1)):
                y = -3+.8*j+.4*k+.2*i
                p = [s*(.2+draft*(y+1.8)),y,.22*t]
                seat(m,p)
                seat(parts[-1],p)


@pytest.mark.parametrize('draft',[.01,.025,.05])
def test_saddle(draft):
    parts = [m for _,m in saddle(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(6*2.4*1.1+.36*.44*(.4-2*1.38*draft))


@pytest.mark.parametrize('i,a',list(product(range(7),range(3))))
def test_damage(i,a):
    parts = [m for _,m in saddle()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.025)


def test_bearings():
    ribs = [m.vertices for r,m in arch() if r in ('oak','honey')]
    for s in (-1,1):
        for i in range(11):
            x = s*(3+2*i)
            faces = [v[v[:,0]==x] for v in ribs if x in v[:,0]]
            assert len(faces)==(3 if i in (0,10) else 6)
            for j,f in enumerate(faces):
                np.testing.assert_allclose(sorted(f[:,1]),-3-.15*i*i+.8*(j%3+np.array([0,0,1,1])))


def test_crossing():
    c = Counter(r for r,_ in builder('luzern_reuss')())
    assert c['key']==15 and c['spandrel']==270 and c['mast']==8
    assert c['tile']+c['clay']==19616
