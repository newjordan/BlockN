from collections import Counter
import numpy as np
import pytest
from core.architecture.parochu import stack
from core.architecture.timber_monuments import builder


def seated(parts):
    for key in parts[-2:]:
        lo,hi = key.bounds[:,1]
        if not np.allclose([lo,hi],[-8,0]):
            return False
        outline = key.vertices[key.vertices[:,1]==lo][:,[0,2]]
        for i,m in enumerate(parts[:-2]):
            for x,z in outline:
                if z*(-1)**i>0:
                    continue
                for y in (i//2-8,i//2-7):
                    if not np.any(np.linalg.norm(m.vertices-[x,y,z],axis=1)<1e-8):
                        return False
    return True


@pytest.mark.parametrize('i',range(18))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in stack()]
    assert seated(parts)
    parts[i].apply_translation(.025*d)
    assert not seated(parts)


def test_course_bearings():
    parts = [m for _,m in stack()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.7*sum(12+2.25*n for n in range(1,9)))
    for a,b in zip(parts[:14],parts[2:16]):
        tooth = a.vertices[a.vertices[:,1]==a.bounds[1,1]]
        assert len(tooth)==6
        assert tooth[0,1]==pytest.approx(b.bounds[0,1]+.2)
        assert b.bounds[1,0]-a.bounds[1,0]==pytest.approx(2.25)
        for p in tooth:
            assert np.any(np.linalg.norm(b.vertices-p,axis=1)<1e-8)


def test_bridge():
    c = Counter(r for r,_ in builder('parochu')())
    assert c['tail']==c['mate']==112 and c['butterfly']==28
    assert c['girder']==21 and c['cord']==225 and c['rafter']==4800
    assert c['shake']==7680+2*16*4*(6+8+6+8)
