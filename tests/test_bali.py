from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bali import splice, crossing
from core.architecture.timber_monuments import builder


def registered(parts,draw):
    for index,stations in enumerate(([-.32,-.14,.14,.32],[-.14,0,.14],
                                     [-.49,-.32,-.14,0,.14,.32,.49])):
        for z,x,h in product(stations,(2.92,3.08),(.22,.38)):
            u = x+draw*max(0,1-abs(z)/.32)
            point = [u,14-u+h,z]
            if np.linalg.norm(parts[index].vertices-point,axis=1).min()>1e-8:
                return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(index,axis):
    parts = [m for _,m in splice()]
    assert registered(parts,.008)
    parts[index].apply_translation(.01*axis)
    assert not registered(parts,.008)


def test_draw():
    for d in np.linspace(0,.008,17):
        parts = [m for _,m in splice(d)]
        assert registered(parts,d)
        assert all(m.is_volume for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(2*.6*.64+.34*.16**2)
        if d:
            assert not registered(parts[:2]+[list(splice(0))[-1][1]],d)


def test_levels():
    for rise in (0,3):
        steps = [m.bounds for role,m in crossing(rise) if role=='tread']
        np.testing.assert_allclose([b[1,1] for b in steps],.18+np.arange(1,21)*rise/20)
        assert steps[0][0,2]==10 and steps[-1][1,2]==20


def test_court():
    counts = Counter(role for role,m in builder('bali')())
    assert counts['mast']==9 and counts['pool']==3 and counts['tread']==240
    assert counts['fork']==counts['pin']==counts['tongue']==counts['float']==144
    assert counts['pillar']==counts['ring']==288
    assert sum(counts[k] for k in ('ijuk','fibre','thatch'))==15840
