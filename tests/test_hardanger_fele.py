from collections import Counter
import numpy as np
import pytest
from core.architecture.hardanger_fele import fork, strand, truss
from core.architecture.timber_monuments import builder


def inspect(parts):
    stem,front,back,low,high,tie = parts
    assert np.allclose(stem.bounds,[[-.48,-2,-.46],[.48,0,.46]])
    for m in parts[1:]:
        assert np.allclose(m.bounds[:,0],[-.48,.48])
    for m,z in [(front,-.46),(back,.21)]:
        assert np.allclose(m.bounds[:,1:],[[0,z],[.94,z+.25]])
    for m in low,high,tie:
        assert np.allclose(m.bounds[:,2],[-.21,.21])
    assert np.allclose(tie.bounds[:,1],[.24,.94])
    for x in [-.48,.48]:
        for m,ys in [(low,[0,.12+.18*x]),(high,[.12+.18*x,.24])]:
            y = m.vertices[np.isclose(m.vertices[:,0],x),1]
            assert np.allclose(sorted(y),np.repeat(ys,2))


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(part,delta):
    parts = [m for _,m in fork()]
    inspect(parts)
    parts[part].apply_translation(delta)
    with pytest.raises(AssertionError):
        inspect(parts)


def test_bearing():
    parts = [m for _,m in fork()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.96*2.94*.92)
    pieces = list(truss(0,20))
    for r,m in pieces:
        if r=='tongue':
            assert sum(np.isclose(m.bounds[:,0,None],t.bounds[:,0]).any()
                       for role,t in pieces if role=='tie')==2


def test_weave():
    for j,i in enumerate(range(-24,25,12)):
        a,b = np.array(strand(i,1)),np.array(strand(i,-1))
        assert np.allclose(a-b,[0,(-1)**j*.68,0])
    # Minimum spacing of synchronised centres along every linear facet.
    for i in range(-24,24):
        a,b = [np.subtract(strand(k,1),strand(k,-1)) for k in (i,i+1)]
        d = b-a
        assert np.linalg.norm(a+d*np.clip(-a@d/(d@d),0,1))>.31


def test_moot():
    counts = Counter(r for r,_ in builder('hardanger_fele')())
    assert counts['mast']==counts['oak']==counts['birch']==190
    assert counts['prong']==380 and counts['red']==4560
    assert counts['slate']+counts['pine']==256*(44*4+7)
    assert counts['ridge']==7
