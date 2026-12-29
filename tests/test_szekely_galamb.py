from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.szekely_galamb import bent, STATIONS
from core.architecture.timber_monuments import builder


def fit(parts,p):
    def corner(m,point):
        assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    for n,x in enumerate(STATIONS):
        fork,pin = [m for _,m in parts[1+2*n:3+2*n]]
        for a,b in product((-1,1),repeat=2):
            u,v = x+a*p,9.7+b*p
            for z in (-.4,-.14,.14,.4):
                for m in (parts[0][1],fork):
                    corner(m,[u,v,z])
                    corner(m,[x+a*.6,9.7+b*.7,z])
            for z in (-.74,.74):
                corner(pin,[u,v,z])


@pytest.mark.parametrize('i,d',list(product(range(9),range(3))))
def test_damage(i,d):
    parts = list(bent())
    parts[i][1].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.1)


@pytest.mark.parametrize('p',[.06,.1,.15])
def test_weave(p):
    parts = list(bent(p))
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(
        30*1.4*1.2+4*(8.6*1.2**2+.28*(2*p)**2))


def test_procession():
    c = Counter(r for r,m in builder('szekely_galamb')())
    assert c['fork']==c['drift']==48 and c['lintel']==12
    assert c['divider']==1968 and c['kawara']==24000 and c['seat']==864
