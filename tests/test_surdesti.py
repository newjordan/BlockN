from collections import Counter
import numpy as np
import pytest
from core.architecture.surdesti import sill
from core.architecture.timber_monuments import builder


def fits(left,right,key):
    # Key projects 220 mm beyond each cheek. Both webs must carry all four seat corners.
    for vertex in key.vertices:
        p = vertex.copy()
        p[0] += .22 if p[0]<key.bounds[:,0].mean() else -.22
        m = left if p[1]<.85 else right
        if not np.isclose(m.vertices,p).all(1).any():
            return False
    return True


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('n',[0,1])
def test_hook_damage(axis,part,n):
    for x in (-7,-4,4,7):
        beams = [m for _,m in sill(x)]
        assert sum(m.volume for m in beams)==pytest.approx(44*.8*.9+2*.44*.54*.3)
        joint = [beams[n],beams[n+1],beams[n+3]]
        assert fits(*joint)
        joint[part].apply_translation(.06*axis)
        assert not fits(*joint)


def test_church():
    c = Counter(role for role,m in builder('surdesti')())
    assert c['key']==8 and c['spar']==180 and c['seat']==24
    assert c['ash']+c['slate']+c['smoke']==24320
    assert c['rafter']==148 and c['gold']==12
