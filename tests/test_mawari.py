from collections import Counter, defaultdict
import numpy as np
import pytest
from core.architecture import mawari, timber_monuments


def parts(stock):
    p = defaultdict(list)
    for k,m in stock:
        p[k].append(m)
    return p


def check(p):
    assert len(p['tenon'])==len(p['fork'])==2
    shaft,wheel = p['journal'][0],p['roller'][0]
    assert np.allclose(shaft.centroid,[0,1,0])
    assert np.allclose(shaft.centroid,wheel.centroid)
    r = lambda m: np.linalg.norm(m.vertices[:,:2]-[0,1],axis=1)
    assert np.isclose(r(wheel).min()-r(shaft).max(),.005)
    for i,(fork,key) in enumerate(zip(p['fork'],p['tenon'])):
        assert np.isclose(fork.bounds[0,1],p['sole'][0].bounds[1,1])
        assert np.isclose(key.bounds[1-i,2],shaft.bounds[i,2])
        for z in fork.bounds[:,2]:
            assert key.bounds[0,2]<=z<=key.bounds[1,2]
            for x in key.bounds[:,0]:
                for y in key.bounds[:,1]:
                    assert np.linalg.norm(fork.vertices-[x,y,z],axis=1).min()<1e-7


@pytest.mark.parametrize('fault',['missing','fork','tenon','journal','roller','sole'])
def test_damage(fault):
    p = parts(mawari.bogie())
    check(p)
    if fault=='missing':
        p['tenon'].pop()
    else:
        p[fault][-1].apply_translation([0,.12,.15])
    with pytest.raises(AssertionError):
        check(p)


@pytest.mark.parametrize('a',[0,.21,1.47,np.pi])
def test_support(a):
    p = parts(mawari.disk(a))
    assert all(m.is_volume for k in ("apron","race","board") for m in p[k][:16])
    assert np.isclose(min(m.bounds[0,1] for m in p['race']),max(m.bounds[1,1] for m in p['roller']))
    assert all(np.linalg.norm(m.vertices[:,[0,2]],axis=1).max()<9.04*np.cos(np.pi/96)
               for k in ('board','screen','chord') for m in p[k])
    assert np.allclose(p['screen'][-1].centroid,[7.52*np.cos(a),8,-7.52*np.sin(a)])
    assert np.isclose(p['chord'][0].bounds[0,1],p['race'][0].bounds[1,1])
    assert np.isclose(p['chord'][1].bounds[1,1],p['board'][0].bounds[0,1])


def test_theatre():
    c = Counter(k for k,m in timber_monuments.builder('mawari')())
    assert c['roller']==48 and c['tenon']==96 and c['diagonal']==160
    assert c['ridge']==3 and c['mat']==1000 and c['board']==3072
