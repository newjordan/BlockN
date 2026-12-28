from collections import Counter
import numpy as np
import pytest
from core.architecture import ibutsu, timber_monuments


def seating(parts):
    assert set(parts)=={'runner','stud','socket','key'}
    assert all(m.is_volume for m in parts.values())
    stud, socket, key = (parts[k] for k in ('stud','socket','key'))
    assert np.isclose(parts['runner'].bounds[1,1],stud.bounds[0,1])
    assert np.isclose(socket.bounds[0,1],stud.bounds[0,1])
    assert np.isclose(socket.bounds[1,1],key.bounds[0,1])
    assert np.allclose(key.bounds[:,2],[-.79,.79])
    for x in stud.bounds[:,0]:
        for z in stud.bounds[:,2]:
            for y in socket.bounds[:,1]:
                assert np.linalg.norm(socket.vertices-[x,y,z],axis=1).min()<1e-7
    for x in key.bounds[:,0]:
        for y in key.bounds[:,1]:
            for z in stud.bounds[:,2]:
                assert np.linalg.norm(stud.vertices-[x,y,z],axis=1).min()<1e-7


def test_locked():
    seating(dict(ibutsu.shoe()))


@pytest.mark.parametrize('fault',['missing','key','stud','socket','runner'])
def test_damage(fault):
    parts = dict(ibutsu.shoe())
    if fault=='missing':
        del parts['key']
    else:
        parts[fault].apply_translation([0,0,.7] if fault=='key' else [0,.2,0])
    with pytest.raises(AssertionError):
        seating(parts)


@pytest.mark.parametrize('travel',[6,9,15])
def test_track(travel):
    counts = Counter()
    for role,m in timber_monuments.builder('ibutsu')(travel):
        counts[role]+=1
        if role=='runner':
            assert np.isclose(m.bounds[0,1],15)
            assert np.isclose(abs(m.centroid[0]),21)
            assert abs(m.bounds[:,2]).max()<=18
            assert np.isclose(abs(abs(m.centroid[2])-travel),1.5)
        if role=='rail':
            assert np.allclose(m.bounds[:,1:],[ [14,-18],[15,18] ])
        if role=='clay':
            assert m.is_volume and m.centroid[0]>12 and m.bounds[0,1]>-4
    assert counts['runner']==counts['key']==8 and counts['rail']==2
    assert counts['web']==48 and counts['lining']==40 and counts['dais']==2
    assert counts['clay']>600 and counts['queen']==10
