from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.dvina_koch import TIERS, transfer, turn, T
from core.architecture.timber_monuments import builder


def inspect_joint(parts,r,p):
    needle,kerb,drift = parts
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for i,j in product((-1,1),repeat=2):
        for m in (needle,kerb):
            corner(m,.26*i,.36,r+.32*j)
        for m,y in ((needle,0),(needle,.36),(kerb,.36),(kerb,.72),(drift,0),(drift,.72)):
            d = p+y/36
            corner(m,i*d,y,r+j*d)


@pytest.mark.parametrize('a,r,n',TIERS)
@pytest.mark.parametrize('p',[.05,.075,.11])
def test_ring(a,r,n,p):
    parts = [m for _,m in transfer(a,r,p)]
    inspect_joint(parts,r,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    length = np.ptp(parts[0].vertices[:,2])
    assert sum(m.volume for m in parts)==pytest.approx(.72*(length*.52+.64*(2*r*T-.52)))
    # Prove all four corners of each mitre coincide with its neighbour.
    left = parts[1]
    right = turn(left.copy(),1)
    for z,y in product((r-.32,r+.32),(0,.72)):
        for m in (left,right):
            assert np.linalg.norm(m.vertices-[T*z,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('a,r,n',TIERS)
@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(a,r,n,i,k):
    parts = [m for _,m in transfer(a,r)]
    parts[i].apply_translation(.025*np.eye(3)[k])
    with pytest.raises(AssertionError):
        inspect_joint(parts,r,.075)


def test_shipyard():
    counts = Counter(role for role,_ in builder('dvina_koch')())
    assert counts['needle']==counts['kerb']==counts['drift']==counts['mast']==24
    assert counts['spire']==21*4 and counts['keel']==6
    assert counts['chain']==8 and counts['rib']==2880
