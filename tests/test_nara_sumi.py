from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nara_sumi import spindle, SPLAY, kyozo
from core.architecture.timber_monuments import builder


def fit(parts):
    shaft,north,south,*keys = parts
    assert shaft.bounds[:,1]==pytest.approx([1.04,6.92])
    for m in (north,south):
        for p in m.vertices:
            if max(abs(p[0]),abs(p[2]))<=.37:
                # All bore vertices must lie on a shaft plane.
                assert min(abs(shaft.facets_normal@p - np.einsum('ij,ij->i',
                           shaft.facets_normal,shaft.facets_origin)))<1e-8
    for key in keys:
        for p in key.vertices:
            for jaw,s in ((north,1),(south,-1)):
                if s*p[2]>=0:
                    assert np.linalg.norm(jaw.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_shift(part,axis):
    parts = [m for _,m in spindle()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_thrust():
    stock = list(spindle())
    assert all(m.is_volume for _,m in stock)
    assert sum(m.volume for _,m in stock[1:])==pytest.approx(.2*(1.6**2-8*SPLAY*.36**2))
    for a in np.linspace(0,np.pi/4,65):
        shaft,*ring = [m for _,m in kyozo.turn(spindle(),a)]
        assert np.linalg.norm(shaft.vertices[:,::2],axis=1).max()<.4
        assert all(m.bounds[:,1]==pytest.approx([1.3,1.5]) for m in ring)


def test_court():
    c = Counter(r for r,_ in builder('nara_sumi')())
    assert c['north']==c['south']==8 and c['butterfly']==16
    assert c['drawer']==8*8*9*6 and c['race']==c['journal']==64
    assert c['kawara']>=49984
