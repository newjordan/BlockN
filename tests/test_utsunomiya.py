from collections import Counter
import numpy as np
import pytest
from core.architecture.utsunomiya import cradle, sector
from core.architecture.timber_monuments import builder


def seated(parts):
    base,left,right,pin,cone = parts
    axis = pin.bounds.mean(0)
    if not np.allclose(axis,[0,1,0]):
        return False
    for fork,s in [(left,-1),(right,1)]:
        bore = fork.vertices-axis
        radius = np.linalg.norm(bore[:,:2],axis=1)
        if np.isclose(radius,.14).sum()!=128 or not np.isclose(bore[:,2].mean(),s*.68):
            return False
        if not np.isclose(fork.bounds[0,1],base.bounds[1,1]):
            return False
    if not np.allclose(base.centroid[[0,2]],axis[[0,2]]):
        return False
    v = cone.vertices-axis
    return np.isclose(np.linalg.norm(v[:,:2],axis=1),.144).sum()==128 and np.isclose(v[:,2].mean(),0)


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('direction',np.vstack((np.eye(3),-np.eye(3))))
def test_unseat(index,direction):
    parts = [m for _,m in cradle()]
    assert seated(parts)
    parts[index].apply_translation(.06*direction)
    assert not seated(parts)


def test_rolling_ratio_and_track():
    race = sector(0,9.4,10.6,1.6,1.9,True)
    ends = race.vertices[(race.vertices[:,0]==0)&(race.vertices[:,1]<1.9)]
    for angle in np.linspace(0,2*np.pi,41):
        v = list(cradle(-angle/.06))[-1][1].vertices-[0,1,0]
        for z in (-.48,.48):
            r = np.linalg.norm(v[np.isclose(v[:,2],z),:2],axis=1).max()
            assert np.isclose(r*angle/.06,(10+z)*angle)
            assert np.isclose(1+r,np.interp(10+z,*ends[ends[:,2].argsort()][:,[2,1]].T))


def test_precinct():
    counts = Counter(role for role,m in builder('utsunomiya')())
    assert counts['cone']==counts['pin']==24 and counts['fork']==48
    assert counts['race']==192 and counts['web']==144 and counts['chord']==48
    assert counts['mast']==4 and counts['batten']==120 and counts['kawara']==12096
