from collections import Counter
import numpy as np
import pytest
from core.architecture.hardanger import lock, slip
from core.architecture.timber_monuments import builder


def fits(p):
    b = np.array([m.bounds for m in p])
    # Opposite mortise walls and cheeks must be flush with the neck.
    seams = [(0,1,5,0,0),(1,0,5,1,0),(2,1,5,0,2),(3,0,5,1,2),
             (4,0,5,1,1),(6,1,9,0,2),(7,0,9,1,2),(9,1,5,0,1)]
    if not all(np.isclose(b[i,a,k],b[j,c,k]) for i,a,j,c,k in seams):
        return False
    if not np.allclose(b.mean(1)[:,0],[-.275,.275,0,0,0,0,0,0,0,0]):
        return False
    if not np.allclose(b.mean(1)[:,2],[0,0,-.425,.775,.35,.35,.205,.495,.35,.35]):
        return False
    if not np.allclose(b[:4,1,1],0) or not np.allclose(b[6:9,0,1],-.92):
        return False
    return all(np.isclose(y-.15*x,-.72) for x,y,z in p[8].vertices if y>-.85)


@pytest.mark.parametrize('index',range(10))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,delta):
    p = [m for _,m in lock()]
    assert fits(p)
    p[index].apply_translation(delta)
    assert not fits(p)


def test_release():
    p = [m for _,m in lock()]
    assert np.isclose(sum(m.volume for m in p[:4])+p[5].volume,.8)
    assert np.isclose(sum(m.volume for m in p[6:9])+.3*.18*.22,.3*.4*.42)
    with pytest.raises(ValueError):
        next(slip(1))
    for t in (0,6,12,18,24):
        stock = list(slip(t,not t))
        assert sum(r=='dog' for r,m in stock)==2*(t==0)
        for r,m in stock:
            if r=='runner':
                assert np.allclose(m.bounds[:,2],[t-32,t]) and m.bounds[0,1]==0


def test_palace():
    c = Counter(r for r,m in builder('hardanger')())
    assert c['mast']==140 and c['ridge']==5 and c['dog']==c['tusk']==10
    assert c['shake']+c['slate']==33600 and c['rib']==2160 and c['cradle']==80
