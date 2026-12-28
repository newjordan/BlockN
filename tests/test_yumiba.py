from collections import Counter, defaultdict
import numpy as np
import pytest
from core.architecture import yumiba, timber_monuments


def assembly(index):
    parts = defaultdict(list)
    for role,m in yumiba.target(index):
        parts[role].append(m)
    assert np.isclose(parts['bull'][index].centroid[2],1.22)
    assert np.isclose(parts['bull'][index].extents[0],.36-.04*index)
    for meshes in parts.values():
        for m in meshes:
            m.apply_transform(yumiba.turn(index*np.pi/2))
    return parts


def check(p):
    assert all(len(p[k])==n for k,n in [('cotter',1),('pivot',2),('socket',2),('lid',2),('arbor',1)])
    shaft,key = p['arbor'][0],p['cotter'][0]
    assert np.allclose(key.bounds[:,0],[-.75,.75])
    assert np.isclose(key.bounds[0,1],p['lid'][1].bounds[1,1])
    for x in shaft.bounds[:,0]:
        for y in key.bounds[:,1]:
            for z in key.bounds[:,2]:
                assert np.linalg.norm(shaft.vertices-[x,y,z],axis=1).min()<1e-7
    for lid,pin,ring in zip(p['lid'],p['pivot'],p['socket']):
        for x in shaft.bounds[:,0]:
            for z in shaft.bounds[:,2]:
                for y in lid.bounds[:,1]:
                    assert np.linalg.norm(lid.vertices-[x,y,z],axis=1).min()<1e-7
        assert np.allclose(pin.centroid,ring.centroid)
        assert np.isclose(abs(pin.centroid[1])-.2,shaft.bounds[1,1])
        assert np.isclose(np.linalg.norm(ring.vertices[:,[0,2]],axis=1).min()-pin.extents[0]/2,.005)


@pytest.mark.parametrize('index',range(4))
def test_revolve(index):
    check(assembly(index))


@pytest.mark.parametrize('fault',['missing','cotter','arbor','pivot','socket','lid'])
def test_damage(fault):
    parts = assembly(2)
    if fault=='missing':
        del parts['cotter']
    else:
        parts[fault][-1].apply_translation([.25,0,0])
    with pytest.raises(AssertionError):
        check(parts)


def test_range():
    c = Counter(k for k,m in timber_monuments.builder('yumiba')())
    assert c['stave']==960 and c['bull']==80 and c['cotter']==20
    assert c['brace']==160 and c['standard']==21 and c['shachi']>=4
