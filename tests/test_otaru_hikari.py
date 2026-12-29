from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.otaru_hikari import members, spider, facade
from core.architecture.timber_monuments import builder


def fit(parts):
    back,face,bolt,key = parts
    def touch(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,y in product((-.09,.09),repeat=2):
        for plate,z in [(back,.17),(face,-.17)]:
            touch(plate,[x,y,z])
            touch(bolt,[x,y,z])
    for x,y in product((-.04,.04),(-.09,.09)):
        for z in (-.17,-.28-.18*y):
            touch(bolt,[x,y,z])
            edge = key.vertices[np.isclose(key.vertices[:,0],x)]
            ends = edge[edge[:,2]<-.2] if z<-.2 else edge[edge[:,2]>-.2]
            assert len(ends)==2
            lo,hi = sorted(ends,key=lambda p:p[1])
            assert lo[1]<y<hi[1]
            assert np.interp(y,[lo[1],hi[1]],[lo[2],hi[2]])==pytest.approx(z)


@pytest.mark.parametrize('index,axis',list(product(range(4),range(3))))
def test_shift(index,axis):
    parts = [m for _,m in spider()]
    fit(parts)
    parts[index].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_key():
    parts = [m for _,m in spider()]
    assert all(m.is_volume for m in parts)
    assert parts[2].volume==pytest.approx(.36**2*.12+.18**2*.57-.18*.08*.11)
    assert parts[3].volume==pytest.approx(.66*.08*.11)
    v = parts[3].vertices
    v[v[:,2]<-.2,2] = -.28
    with pytest.raises(AssertionError):
        fit(parts)


def test_glass_contacts():
    stock = list(facade(12,11,0))
    panes = [m.bounds for r,m in stock if r in ('blue','ice','amber')]
    for r,m in stock:
        if r not in ('back','face'):
            continue
        overlaps = [np.minimum(m.bounds[1],b)-np.maximum(m.bounds[0],a) for a,b in panes]
        contacts = [d for d in overlaps if min(d[:2])>0]
        assert len(contacts)==4
        assert np.allclose(contacts,[[.38,.38,0]]*4)


def test_palace():
    assert builder('otaru_hikari') is members
    counts = Counter(r for r,_ in members())
    assert counts['spire']==7 and counts['walk']==6
    assert counts['face']==counts['bolt']==counts['back']==counts['kusabi']==308
    assert counts['post']==360 and counts['wire']==42
