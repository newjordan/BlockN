from collections import Counter
import numpy as np
import pytest
from core.architecture.taktsang import stack
from core.architecture.timber_monuments import builder


def registered(parts):
    for beam in parts[:4]:
        for key in parts[4:]:
            for h in beam.bounds[:,1]:
                for x,y,z in key.vertices:
                    if y>key.bounds[0,1]:
                        w = z if abs(z)<.7 else z*(1+.06*h)/(1+.06*y)
                        if not np.isclose(beam.vertices,[x,h,w],atol=1e-7,rtol=0).all(1).any():
                            return False
    return all(np.isclose(a.bounds[1,1],b.bounds[0,1]) for a,b in zip(parts[:3],parts[1:4]))


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('part',range(6))
def test_damage(axis,part):
    parts = [m for _,m in stack()]
    assert registered(parts)
    parts[part].apply_translation(.05*axis)
    assert not registered(parts)


def test_ascent():
    counts = Counter()
    stairs = []
    for role,m in builder('taktsang')():
        counts[role] += 1
        if role=='tread':
            stairs.append(m.bounds)
    assert counts['sword']==90 and counts['reach']==45 and counts['copper']==520
    assert len(stairs)==160
    for n in range(4):
        flight = np.array(stairs[n*40:n*40+40])
        np.testing.assert_allclose(flight[:-1,1,:2],flight[1:,0,:2],atol=1e-8)
        assert flight[-1,1,1]==pytest.approx(8*(n+1))
        assert flight[-1,1,0]==pytest.approx(26*(n-1)-8.3)
