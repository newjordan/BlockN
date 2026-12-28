from collections import Counter
import numpy as np
import pytest
from core.architecture.gion import loom, reed
from core.architecture.timber_monuments import builder


def seated(parts):
    for s,(sword,lower,upper,bush) in zip((-1,1),(parts[:4],parts[4:8])):
        if not np.allclose(bush.centroid,[0,0,2*s]):
            return False
        for m in (lower,upper):
            v = m.vertices
            if np.count_nonzero(np.isclose(v[:,1],-2.625+.1*v[:,0]))!=4:
                return False
            if not np.allclose(m.bounds[:,2],2*s+np.array([-.1,.1])):
                return False
        for m in (sword,parts[8]):
            for y in (-2.7,-2.55):
                for z in (2*s-.1,2*s+.1):
                    if not np.any(np.all(np.isclose(m.vertices,[.14,y,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('index',range(9))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,shift):
    parts = [m for _,m in reed()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_split():
    parts = [m for _,m in reed()]
    sword,lower,upper = parts[:3]
    assert all(m.is_volume for m in parts)
    assert np.isclose(2*(sword.volume+(lower.volume+upper.volume)*.6/.96)+parts[8].volume,
                      2*.6*.6*2.68+.28*.45*(5.1-1.2))
    lower.apply_transform(np.diag([-1,1,-1,1])).apply_translation([0,0,-4])
    assert not seated(parts)


def test_shed():
    for a in np.linspace(-.24,.24,31):
        parts = list(loom(a))
        warp = [m.bounds for r,m in parts if r in ('silk','gold')]
        dents = [m.bounds for r,m in parts if r=='dent']
        for w,l,r in zip(warp,dents,dents[1:]):
            assert l[1,2]<w[0,2]<w[1,2]<r[0,2]
        for role,m in parts:
            if role=='lay':
                assert m.bounds[1,1]<warp[0][0,1]
            if role=='caprail':
                assert m.bounds[0,1]>warp[0][1,1]


def test_palace():
    c = Counter(r for r,m in builder('gion')())
    assert c['lay']==72 and c['upper']==c['lower']==144
    assert c['dent']==2376 and c['arch']==2448 and c['kawara']==14400
