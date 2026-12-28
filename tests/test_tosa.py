from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tosa import swivel, STEP
from core.architecture.timber_monuments import builder


def seated(parts):
    for role,r,y in [('eye',.27,[-.4,.4]),('journal',.26,[-.4,.44])]:
        m = parts[role]
        radius = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
        if np.isclose(radius,r).sum()!=64 or not np.allclose(m.bounds[:,1],y):
            return False
    for role,x,y,z in [('cap',.16,[.44,.72],.16),('tenon',.16,[.72,.86],.07),
                       ('key',.69,[.72,.86],.07)]:
        for p in product([-x,x],y,[-z,z]):
            if np.linalg.norm(parts[role].vertices-p,axis=1).min()>1e-8:
                return False
    return True


@pytest.mark.parametrize('role',['eye','journal','cap','key','tenon'])
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(role,axis):
    parts = dict(swivel(.4))
    assert seated(parts)
    parts[role].apply_translation(.02*axis)
    assert not seated(parts)


def test_sweep():
    for angle in STEP/2+np.linspace(0,1.4,57):
        parts = dict(swivel(angle))
        assert seated(parts)
        # Chord to next pile exceeds entire leaf's swept radius plus pile radius.
        for role,m in swivel(angle):
            if role not in ("boom","tooth","spar"):
                continue
            assert np.linalg.norm(m.vertices[:,[0,2]],axis=1).max()+.51 < 72*np.sin(STEP/2)
        assert parts['eye'].is_volume
        assert parts['eye'].volume==pytest.approx(.8*(1-16*.27**2*np.sin(np.pi/16)))


def test_exchange():
    counts = Counter(role for role,m in builder('tosa')())
    assert counts['journal']==counts['eye']==counts['key']==12
    assert counts['cedar']==84 and counts['pillar']==75 and counts['tooth']==96
    assert counts['kawara']==16128 and counts['rafter']==2304
