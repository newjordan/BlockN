from collections import Counter
import numpy as np
import pytest
from core.architecture.amsterdam import lock, cradle, GRADE
from core.architecture.timber_monuments import builder


def fits(parts):
    way,shoe,sole,gib = parts
    for stock in (way,shoe):
        for key,y in [(sole,.26),(gib,.48)]:
            if np.count_nonzero(np.isclose(key.vertices[:,1],y)) != 4:
                return False
            for corner in key.vertices[np.isclose(key.vertices[:,1],y)]:
                d = stock.vertices-corner
                if not np.any((np.linalg.norm(d[:,:2],axis=1)<1e-8)&(stock.vertices[:,2]*corner[2]>0)):
                    return False
    return np.allclose(sole.vertices[sole.vertices[:,1]>.26],gib.vertices[gib.vertices[:,1]<.48]) and all(abs(m.bounds[:,2].sum())<1e-8 for m in parts)


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_shift(i,d):
    parts = [m for _,m in lock()]
    assert fits(parts)
    parts[i].apply_translation(.015*d)
    assert not fits(parts)


def test_partition():
    parts = [m for _,m in lock()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(3*(.58*.14+1.04*.76)+.28*.22*.66)


def test_launch():
    for t in np.linspace(0,12.5,26):
        parts = list(cradle(t))
        assert sum(r in ('gib','sole') for r,_ in parts)==(0 if t else 52)
        for s in (-1,1):
            def extent(role):
                return np.array([m.bounds for r,m in parts if r==role and m.bounds[0,2]*s>0])
            shoes,ways = extent('shoe'),extent('way')
            assert shoes[0,0,0]>=ways[0,0,0] and shoes[-1,1,0]<=ways[-1,1,0]
            assert np.allclose(shoes[:-1,1,0],shoes[1:,0,0])
            assert np.allclose(shoes[:,1,1],ways[1:,1,1]+.26)
            shift = GRADE[:3,:3] @ (shoes[0,0]-[-19.5,.14,s*2.4-.52])
            assert shift[1]==pytest.approx(shift[0]/16)
            assert np.linalg.norm(shift)==pytest.approx(t)
    with pytest.raises(ValueError):
        list(cradle(12.51))


def test_yard():
    c = Counter(r for r,_ in builder('amsterdam')())
    assert c['shoe']==c['sole']==c['gib']==78
    assert c['futtock']==7056 and c['strake']+c['tar']==3744
    assert c['board']==2880 and c['sheer']==12
