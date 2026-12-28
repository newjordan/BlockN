from collections import Counter
import numpy as np
import pytest
from core.architecture.sado_kin import spindle, hoist
from core.architecture.timber_monuments import builder


def inspect(parts):
    for m in parts:
        assert m.is_volume and m.area_faces.min()>1e-9
    for i,s in enumerate((-1,1)):
        shell,key = parts[2*i:2*i+2]
        assert np.allclose(shell.bounds.mean(0),[0,s*np.sqrt(3)/4,0])
        assert np.allclose(key.bounds.mean(0),[0,s*.35,0])
        for x in key.bounds[:,0]:
            for m,y in [(shell,s*.5),(parts[-1],s*.2)]:
                for z in m.bounds[:,2]:
                    assert np.min(np.linalg.norm(m.vertices-[x,y,z],axis=1))<1e-9
    assert np.allclose(parts[-1].bounds,[[-.3,-.3,-3.6],[.3,.3,3.6]])
    assert sum(m.volume for m in parts)==pytest.approx(4.5*np.sqrt(3)+4.2*.32+.4*.12)


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('shift',[-.04,.04])
def test_damage(i,axis,shift):
    parts = [m for _,m in spindle()]
    inspect(parts)
    parts[i].apply_translation(np.eye(3)[axis]*shift)
    with pytest.raises(AssertionError):
        inspect(parts)


def test_transfer():
    levels = []
    for a in np.linspace(-np.pi,np.pi,73):
        p = list(hoist(a))
        fall,skip = (dict(p)[r].bounds for r in ('fall','skip'))
        assert fall[0,1]==pytest.approx(skip[1,1])
        assert fall[0,0]==pytest.approx(max(m.bounds[1,0] for r,m in p if r=='shell'))
        assert skip[0,0]>-.25 and skip[1,0]<2.25 and skip[0,1]>-13
        levels.append(skip[1,1])
    assert levels[-1]-levels[0]==pytest.approx(6)
    assert np.all((np.diff(levels)>0)&(np.diff(levels)<.088))


def test_palace():
    c = Counter(r for r,_ in builder('sado_kin')())
    assert c['shell']==c['spline']==c['hub']==14 and c['step']==896
    assert c['hashira']==112 and c['kusabi']==224 and c['tread']==120
    assert c['kawara']==7*(4*45*10+4*32*14)
