from collections import Counter
import numpy as np
import pytest
from core.architecture.omiwa import jamb, mitsutorii
from core.architecture.timber_monuments import builder


def fitted(parts):
    post,low,high = parts
    for x in (-.7,.7):
        for y in (7,8.3):
            for z in (-.36,.36):
                if not np.isclose(post.vertices,[x,y,z]).all(1).any():
                    return False
    for m in (low,high):
        if not np.allclose(m.bounds[:,[0,2]],[[-.98,-.36],[.98,.36]]):
            return False
    if not np.allclose([low.bounds[0,1],high.bounds[1,1]],[7.9,8.3]):
        return False
    for x in (-.98,.98):
        for s in (-1,1):
            for y,z in ((.16,.36),(.16,.09),(.24,.135)):
                for m in (low,high):
                    if not np.isclose(m.vertices,[x,7.9+y+.1*x,s*z]).all(1).any():
                        return False
    return True


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(i,delta):
    parts = [m for _,m in jamb(False)]
    assert fitted(parts)
    parts[i].apply_translation(delta)
    assert not fitted(parts)


def test_rib_damage_inside_unchanged_bounds():
    parts = [m for _,m in jamb(False)]
    v = parts[1].vertices
    v[np.isclose(v[:,2],.135),2] -= .03
    assert not fitted(parts)


def test_fill_and_bearings():
    gate = list(mitsutorii())
    assert all(m.is_volume for _,m in gate)
    def pick(role):
        return [m for r,m in gate if r==role]
    assert sum(m.volume for m in pick('pillar'))==pytest.approx(2*1.4**2*(9.4+15.4)-6*1.4*.72*1.3)
    for lo,hi in zip(pick('feather'),pick('socket'),strict=True):
        assert lo.volume+hi.volume==pytest.approx(1.96*.72*.4)
        x = lo.bounds.mean(0)[0]
        beam, = [m for m in pick('sash') if np.isclose(m.bounds[1,1],lo.bounds[0,1])]
        assert beam.bounds[0,0]<x-.98<x+.98<beam.bounds[1,0]
        assert np.allclose(beam.bounds[:,2],lo.bounds[:,2])
    for post in pick('pillar'):
        x = post.bounds.mean(0)[0]
        cap = [m for m in pick('shimaki') if m.bounds[0,0]<=x<=m.bounds[1,0]]
        assert len(cap)==2 and all(np.isclose(m.bounds[0,1],post.bounds[1,1]) for m in cap)


def test_procession():
    c = Counter(r for r,m in builder('omiwa')())
    assert c['feather']==c['socket']==6 and c['pillar']==4
    assert c['trunk']==60 and c['tread']==192 and c['dais']==12
