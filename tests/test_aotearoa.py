from collections import Counter
import numpy as np
import pytest
from core.architecture.aotearoa import scarf
from core.architecture.timber_monuments import builder


def fitted(parts):
    nose,heel,*bands = parts
    if not np.allclose(nose.bounds,[[-.6,0,-2],[.6,1.2,1]]) or not np.allclose(
            heel.bounds,[[-.6,0,-1],[.6,1.2,2]]):
        return False
    for band,z in zip(bands,(-.8,.64),strict=True):
        if not np.allclose(band.bounds,[[-.6,0,z],[.6,1.2,z+.16]]):
            return False
        for part in (nose,heel):
            for end in (z,z+.16):
                for x in (-.5,.5):
                    for y in (.72,.1 if part is heel else 1.1):
                        if not np.any(np.all(np.isclose(part.vertices,[x,y,end]),axis=1)):
                            return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(i,delta):
    parts = [m for _,m in scarf()]
    assert fitted(parts)
    parts[i].apply_translation(delta)
    assert not fitted(parts)


def test_capture():
    p = [m for _,m in scarf()]
    assert sum(m.volume for m in p)==pytest.approx(4*1.2**2)
    for b in p[2:]:
        assert b.euler_number==0 and b.volume==pytest.approx(.44*.16)
    for m in p[:2]:
        for z in (-.24,.24):
            assert any(np.allclose(v,[.6,.48,z]) for v in m.vertices)


def test_precinct():
    c = Counter(r for r,_ in builder('aotearoa')())
    assert c['peg']==39 and c['pillar']==78 and c['barge']==240
    assert c['reed']+c['straw']==13824 and c['flax']==18 and c['seat']==180
