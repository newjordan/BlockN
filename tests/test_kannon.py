from collections import Counter
import numpy as np
import pytest
from core.architecture import kannon as k, timber_monuments


def inspect(parts,r,y):
    assert set(parts)=={'heel','hook','crosskey'}
    a,b,p = parts.values()
    for m in parts.values():
        assert m.is_volume
        v = m.vertices.copy()
        ends = abs(v[:,0])>1
        v[ends,0] *= r/-v[ends,2]
        v[:,1] -= y+k.PITCH*v[:,0]/(2*r*k.T)
        m.vertices[:] = v
        if m is p:
            assert np.allclose([v.min(0),v.max(0)],[[-.065,-.075,-r-.18],[.065,.085,-r+.18]])
        else:
            assert np.allclose([v[:,1].min(),v[:,1].max()],[-.14,.14])
            for x in (-.065,.065):
                for z in (-r-.11,-r+.11):
                    point = [x,-.075 if m is a else .085,z]
                    assert np.linalg.norm(v-point,axis=1).min()<1e-8
    assert np.isclose(a.volume+b.volume+p.volume*.22/.36,2*r*k.T*.28*.22)


@pytest.mark.parametrize('r',[20.2,23.8])
def test_mitre(r):
    parts = dict(k.scarf(r,2,k.PITCH))
    inspect({n:m.copy() for n,m in parts.items()},r,2)
    next_leaf = dict(k.turn(k.scarf(r,2+k.PITCH,k.PITCH),-k.pi/16))['heel']
    for v in parts['hook'].vertices:
        if v[0]>1:
            assert np.linalg.norm(next_leaf.vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('fault',['heel','hook','crosskey','lost','fat','reverse'])
def test_damage(fault):
    p = dict(k.scarf(20.2,2,-k.PITCH if fault=='reverse' else k.PITCH))
    if fault=='lost':
        del p['crosskey']
    elif fault=='fat':
        p['crosskey'].apply_scale([1.1,1,1])
    elif fault!='reverse':
        p[fault].apply_translation([.02,0,0])
    with pytest.raises(AssertionError):
        inspect(p,20.2,2)


def test_ramp_continuity():
    last = None
    for i in range(65):
        planks = [m for n,m in k.turn(k.flight(i),-i*k.pi/16) if n=='walk']
        if last is not None:
            for v in last:
                assert np.linalg.norm(planks[0].vertices-v,axis=1).min()<1e-7
        # Select the radial end even on flat landings.
        last = planks[-1].vertices[planks[-1].vertices @ [np.cos(i*k.pi/16)-k.T*np.sin(i*k.pi/16),0,np.sin(i*k.pi/16)+k.T*np.cos(i*k.pi/16)]>-1e-7]
        assert len(last)==4
    assert np.isclose(last[:,1].max(),17)


def test_hall():
    c = Counter(n for n,m in timber_monuments.builder('kannon')())
    assert c['walk']==2080 and c['landing']==96 and c['saddle']==260
    assert c['heel']==c['hook']==c['crosskey']==252
    assert c['fanrib']==c['kawara']==10240 and c['paper']==3
    assert sum(c.values())>30000
