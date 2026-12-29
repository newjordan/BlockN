from collections import Counter
import numpy as np
import pytest
from core.architecture.shizuoka_tako import LEVELS, T, socket, umbrella
from core.architecture.timber_monuments import builder


def seated(parts):
    collar,a,b,rib,peg = parts
    for m in (a,b,rib):
        assert m.bounds[0,0]==pytest.approx(collar.bounds[1,0])
        for z in m.bounds[:,2]:
            for p in peg.vertices[np.isclose(peg.vertices[:,2],z)]:
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        assert sum(np.isclose(m.vertices[:,2],m.bounds[0,2]))>=8
    assert np.allclose([a.bounds[1,2],b.bounds[0,2]],rib.bounds[:,2])
    assert np.allclose(collar.bounds.mean(0),[1.3,0,0])
    assert np.allclose(peg.bounds[:,2],[-.8,.8])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for _,m in socket()]
    seated(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seated(parts)


def test_volume():
    c,a,b,r,p = [m for _,m in socket()]
    assert all(m.is_volume for m in (c,a,b,r,p))
    assert c.volume==pytest.approx(T*(1.6**2-1)*1.4)
    assert (a.volume+b.volume+r.volume+p.volume)==pytest.approx(
        2*.38*1.16*1.3+.44*.8*10.4+.4*.36*.3)


@pytest.mark.parametrize('h',LEVELS)
def test_lock(h):
    stream = umbrella(h)
    mast,stop,cap,collar = [next(stream)[1] for _ in range(4)]
    assert mast.area_faces.min()>1e-6
    assert mast.volume==pytest.approx(8*T*30-4*2*.4*.5)
    assert stop.bounds[1,1]==pytest.approx(collar.bounds[0,1])
    for x,y,z in stop.vertices:
        assert np.linalg.norm(mast.vertices-[np.sign(x),y,z],axis=1).min()<1e-8
    with pytest.raises(ValueError):
        next(umbrella(h+1))


def test_palace():
    c = Counter(role for role,_ in builder('shizuoka_tako')())
    assert c['stop']==6 and c['peg']==c['rib']==48 and c['fork']==96
    assert c['bamboo']==20736 and c['hoop']==864 and c['kawara']>10000
