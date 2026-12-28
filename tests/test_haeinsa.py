from collections import Counter
import numpy as np
import pytest
from core.architecture.haeinsa import rack, wall, LEVELS
from core.architecture.timber_monuments import builder


def registered(post, shelf, key, side):
    def has(mesh, point):
        return np.isclose(mesh.vertices,point).all(1).any()
    for y in shelf.bounds[:,1]:
        for z in (-.14,.14):
            for x in post.bounds[:,0]:
                if not has(post,(x,y,z)) or not has(shelf,(x,y,z)):
                    return False
        for z in key.bounds[:,2]:
            edge = key.vertices[np.isclose(key.vertices[:,2],z)]
            ends = [sorted(edge[np.isclose(edge[:,1],h),0]) for h in key.bounds[:,1]]
            for a,b in zip(*ends):
                x = np.interp(y,key.bounds[:,1],[a,b])
                if not has(shelf,(x,y,z)):
                    return False
    return np.isclose(key.bounds[(1-side)//2,0],post.bounds[(1+side)//2,0])


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('side',[-1,1])
@pytest.mark.parametrize('level',[0,5])
@pytest.mark.parametrize('part',range(3))
def test_rack_damage(axis,side,level,part):
    pieces = list(rack())
    i = (side+1)//2
    joint = [pieces[i][1],[m for r,m in pieces if r=='shelf'][level],
             [m for r,m in pieces if r=='kusabi'][2*level+i]]
    assert all(m.is_volume for m in joint) and registered(*joint,side)
    joint[part].apply_translation(.03*axis)
    assert not registered(*joint,side)


def test_collection():
    tablets = [m.bounds for r,m in rack() if r in ('tablet','index')]
    assert np.allclose(np.array(tablets)[:,0,1],np.repeat(LEVELS,40)+.14)
    for s in (-1,1):
        grids = [m.extents[1] for r,m in wall(s) if r=='lattice']
        assert np.allclose(np.reshape(grids,(14,2,23)).mean(2),[1.3-.38*s,1.3+.38*s])
    c = Counter(r for r,m in builder('haeinsa')())
    assert c['index']+c['tablet']==17280 and c['shelf']==432
    assert c['standard']==144 and c['kusabi']==864 and c['lattice']==2576
    assert c['kawara']==8904
