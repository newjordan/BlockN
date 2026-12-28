from collections import Counter
from math import tau
import numpy as np
import pytest
from core.architecture.mara_choir import roofpoint, yoke
from core.architecture.timber_monuments import builder


def seated(parts):
    beam, hanger, key = parts
    def touches(m, points):
        return all(np.linalg.norm(m.vertices-p,axis=1).min()<1e-7 for p in points)
    cheeks = key.vertices.copy()
    cheeks[:,2] = np.sign(cheeks[:,2])*.2
    socket = beam.vertices[np.isclose(abs(beam.vertices[:,0]),.3)&
                           np.isclose(abs(beam.vertices[:,2]),.2)]
    return (len(socket)==8 and touches(hanger,socket) and touches(hanger,cheeks)
            and np.allclose(key.bounds[:,2],[-.86,.86]))


@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
@pytest.mark.parametrize('index',range(3))
def test_damage(index,delta):
    parts = [m for _,m in yoke()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_twist_and_sockets():
    (_,beam),(_,hanger),(_,key) = yoke()
    assert np.isclose(hanger.volume+key.volume*.4/1.72,1.1**2*.5+.6*.4*1.5)
    for x in np.linspace(.8,3.2,13):
        corners = beam.vertices[np.isclose(beam.vertices[:,0],x)][:,1:]
        assert np.allclose(np.sort(np.sum(corners**2,axis=1)),[.29]*4+[.5]*4)
    for hand in (-1,1):
        for i in range(4):
            for t in np.linspace(0,1,43):
                args = t,0,33.6,29,3.7,.22,hand*tau/4
                assert np.allclose(roofpoint(i,-1,*args),roofpoint(i+1,1,*args))


def test_choir():
    counts = Counter(role for role,_ in builder('mara_choir')())
    assert counts['mast']==28 and counts['post']==112 and counts['pipe']==1008
    assert counts['bearing']==14 and counts['key']==counts['yoke']==7
    assert counts['kawara']+counts['copper']==41664 and counts['rib']==6944
