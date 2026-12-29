from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.curonian_rasos import node, blade, tangent
from core.architecture.timber_monuments import builder


def fit(parts,x):
    for i,m in enumerate(parts):
        for u,v in product((-.05,.05),repeat=2):
            for h in ((-.32,.4) if i==2 else (0,.32 if i^(x//2%2) else -.32)):
                p = [x+u-v,tangent(x,u-v)+h,u+v]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('x,i,axis',list(product((0,10),range(3),range(3))))
def test_damage(x,i,axis):
    parts = [m for _,m in node(x,0)]
    fit(parts,x)
    parts[i].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,x)


def test_weave():
    for x in range(-14,15,2):
        parts = [m for _,m in node(x,0)]
        assert all(m.is_volume for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(2*((2*.9*.28-.28**2)*.64+.21**2*.14+.1**2*.08))
        for d in (-1,1):
            if abs(x+2*d)>14:
                continue
            rib = blade(x,0,d)
            for end,z in ((x,0),(x+2*d,2)):
                shoe = list(node(end,z))[int(d<0)][1]
                distance = np.linalg.norm(rib.vertices[:,None]-shoe.vertices,axis=2)
                assert sum(distance.min(axis=1)<1e-8)==4


def test_hall():
    c = Counter(r for r,_ in builder('curonian_rasos')())
    assert c['sunward']==c['moonward']==c['peg']==217
    assert c['rib']==392 and c['amber']==384
    assert c['copper']+c['jade']+c['sea']==14400
