from collections import Counter
import numpy as np
import pytest
from core.architecture import himuro, timber_monuments


def check(parts):
    assert {'hub','key','shaft','cog','dog','leaf'} <= parts.keys()
    shaft,key,hub = (parts[k][0] for k in ('shaft','key','hub'))
    assert np.isclose(key.bounds[0,0],hub.bounds[1,0])
    assert np.allclose(key.bounds[:,2],[-.57,.57])
    for x in key.bounds[:,0]:
        for y in key.bounds[:,1]:
            for z in shaft.bounds[:,2]:
                assert np.linalg.norm(shaft.vertices-[x,y,z],axis=1).min()<1e-7
    for y in shaft.bounds[:,1]:
        for z in shaft.bounds[:,2]:
            for x in hub.bounds[:,0]:
                assert np.linalg.norm(hub.vertices-[x,y,z],axis=1).min()<1e-7
    assert len(parts['cog'])==12 and len(parts['dog'])==16
    engaged = max(parts['cog'],key=lambda m:m.centroid[2])
    assert np.allclose(engaged.bounds[:,1],[6.875,7.125])
    dogs = sorted(parts['dog'],key=lambda m:abs(m.centroid[1]-7))[:2]
    assert np.allclose(sorted(m.centroid[1] for m in dogs),[6.7,7.3])
    assert all(m.bounds[0,2]<engaged.bounds[1,2]<m.bounds[1,2] for m in dogs)


def assembly(index):
    parts = {}
    for role,m in himuro.hoist(index):
        if role in ('hub','shaft','key'):
            m.apply_translation([0,-7,1.7]).apply_transform(
                himuro.trimesh.transformations.rotation_matrix(index*np.pi/6,[1,0,0]))
        parts.setdefault(role,[]).append(m)
    return parts


@pytest.mark.parametrize('index',range(9))
def test_mesh(index):
    parts = assembly(index)
    check(parts)
    assert np.isclose(parts['leaf'][0].bounds[0,1],index*.6)


@pytest.mark.parametrize('fault',['missing','key','hub','shaft','dog','cog'])
def test_damage(fault):
    parts = assembly(4)
    if fault=='missing':
        del parts['key']
    else:
        for m in parts[fault]:
            m.apply_translation([0,.17,.2])
    with pytest.raises(AssertionError):
        check(parts)


def test_vaults():
    counts = Counter(k for k,m in timber_monuments.builder('himuro')())
    assert counts['rib']==1584 and counts['ice']==1380
    assert counts['bearing']==4 and counts['hub']==2 and counts['cog']==24
    assert counts['kawara']>15000 and counts['king']==5
