from collections import Counter
import numpy as np
import pytest
from core.architecture.roros_skive import A, wheel, turn
from core.architecture.timber_monuments import builder


def seats(parts):
    right,key,left = parts
    for s,m in [(-1,left),(1,right)]:
        for p in key.vertices:
            if p[0]*s>=-1e-9:
                assert np.min(np.linalg.norm(m.vertices-p,axis=1))<1e-8


def seam(parts,i,angle):
    return [parts[j%64].copy().apply_transform(turn(-angle-(2*i+1)*A))
            for j in (4*i,4*i+1,4*i+4)]


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(3))
def test_damage(axis,part):
    joint = seam([m for _,m in wheel()],15,0)
    seats(joint)
    joint[part].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        seats(joint)


def test_ring():
    for a in np.linspace(0,2*np.pi,33):
        parts = [m for _,m in wheel(a)]
        for i in range(16):
            seats(seam(parts,i,a))
    assert all(m.is_volume for m in parts)
    rim,key = parts[:2]
    assert rim.volume+key.volume==pytest.approx(np.tan(A)*((25-16)*.72-(25-4.8**2)*.28))
    assert key.volume==pytest.approx(.6*.28*.72)


def test_exchange():
    c = Counter(role for role,_ in builder('roros_skive')())
    assert c['felloe']==c['butterfly']==c['spoke']==192
    assert c['bearing']==18 and c['deck']==840 and c['kawara']==25088
