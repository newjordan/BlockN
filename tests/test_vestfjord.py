from collections import Counter
import numpy as np
import pytest
from core.architecture.vestfjord import saddle
from core.architecture.timber_monuments import builder


def seated(parts):
    lower,upper,key = parts
    if not np.allclose(key.bounds[:,1],[-.58,.58]):
        return False
    for m,levels in [(lower,(-.4,0)),(upper,(0,.4))]:
        for y in levels:
            for x,_,z in key.vertices:
                if np.linalg.norm(m.vertices-[x,y,z],axis=1).min()>1e-7:
                    return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(3))
def test_damage(index,axis):
    parts = [m for _,m in saddle()]
    assert seated(parts)
    parts[index].apply_translation(.025*axis)
    assert not seated(parts)


def test_saddle():
    lower,upper,key = [m for _,m in saddle()]
    area = (.18+.36)*.21
    assert key.volume==pytest.approx(area*1.16)
    for m in (lower,upper):
        assert m.is_volume and key.is_volume
        assert np.prod(m.extents)-m.volume==pytest.approx(.4*(.8**2+area))
        # Full-width lobes cannot slide laterally through the throat.
        assert np.max(abs(m.vertices[(m.vertices[:,2]==0)&(abs(m.vertices[:,0])<.4),0]))==pytest.approx(.09)


def test_port():
    c = Counter(r for r,m in builder('vestfjord')())
    assert c['head']==c['spine']==c['butterfly']==22
    assert c['cord']==5040 and c['haddock']+c['cod']==10080
    assert c['pile']==54 and c['kawara']==7200 and c['pole']==56
