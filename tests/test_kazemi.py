from collections import Counter, defaultdict
import numpy as np
import pytest
from core.architecture import kazemi as k, timber_monuments


def stock(angle):
    p = defaultdict(list)
    for name,m in k.shutter(angle):
        p[name].append(m)
    return p


def check(p):
    stile, = p['stile']
    assert np.allclose(stile.bounds[:,1],[.44,3.56])
    assert len(p['socket'])==len(p['butterfly'])==4 and len(p['journal'])==2
    for i,y in enumerate((.32,3.68)):
        pin = p['journal'][i]
        jaws = p['socket'][2*i:2*i+2]
        keys = p['butterfly'][2*i:2*i+2]
        for m in [pin,*jaws,*keys]:
            assert m.is_volume and np.allclose(m.bounds[:,1], [y-.12,y+.12])
        assert np.allclose(pin.centroid,[0,y,0])
        assert np.isclose(np.linalg.norm(pin.vertices[:,[0,2]],axis=1).max(),.1)
        for key in keys:
            for v in key.vertices:
                for jaw in jaws:
                    if jaw.bounds[0,2]-1e-8 <= v[2] <= jaw.bounds[1,2]+1e-8:
                        assert np.linalg.norm(jaw.vertices-v,axis=1).min()<1e-7
        area = 16*.103**2*np.sin(np.pi/16)
        assert np.isclose(sum(m.volume for m in jaws+keys),(.88*.48-area)*.24)
        for jaw in jaws:
            r = np.linalg.norm(jaw.vertices[:,[0,2]],axis=1)
            assert np.count_nonzero(np.isclose(r,.103))==34
            assert r.min()*np.cos(np.pi/32)>.1


@pytest.mark.parametrize('angle',[-90,-48,0,48,90])
def test_sweep(angle):
    p = stock(angle)
    check(p)
    for role in ('stile','batten','cedar'):
        for m in p[role]:
            assert np.linalg.norm(m.vertices[:,[0,2]],axis=1).max()<.92
    assert np.isclose(p['cedar'][-1].centroid[2],-.5*np.sin(np.radians(angle)))


@pytest.mark.parametrize('fault',['missing','socket','journal','butterfly','stile','fat','short'])
def test_damage(fault):
    p = stock(48)
    if fault=='missing':
        p['butterfly'].pop()
    elif fault=='fat':
        p['journal'][0].apply_scale([1.1,1,1.1])
    elif fault=='short':
        p['journal'][1].apply_translation([0,.02,0])
    else:
        p[fault][0].apply_translation([.05,.01 if fault=='stile' else 0,0])
    with pytest.raises(AssertionError):
        check(p)


def test_wind_castle():
    counts = Counter(name for name,m in timber_monuments.builder('kazemi')())
    assert counts['shinbashira']==4 and counts['shachi']==28
    assert counts['socket']==counts['butterfly']==240 and counts['journal']==120
    assert counts['cedar']==960 and counts['windbrace']==93
    assert counts['walk']==240 and counts['rafter']==2880
    assert sum(counts.values())>30000
