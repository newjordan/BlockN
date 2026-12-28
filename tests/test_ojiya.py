from collections import Counter
import numpy as np
import pytest
from core.architecture.ojiya import rocker
from core.architecture.timber_monuments import builder


def seated(parts, angle):
    centers = [[0,0,0],[0,0,-.24],[0,0,-.39],[0,0,.24],[0,0,.39],[0,0,0]]
    for s in (-1,1):
        x,y = s*.9*np.cos(angle),s*.9*np.sin(angle)
        centers.extend([[x*.59/.9,y*.59/.9,0],[x,y-.8,0],[x,y-1.65,0],
                        [x,y-3.65,0],[x,y-2.65,-1.44],[x,y-2.65,1.44]])
    return np.allclose([m.bounds.mean(0) for m in parts],centers)


@pytest.mark.parametrize('index',range(18))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(index,delta):
    parts = [m for _,m in rocker(.36)]
    assert seated(parts,.36)
    parts[index].apply_translation(delta)
    assert not seated(parts,.36)


def test_shed_motion():
    for angle in np.linspace(-.36,.36,73):
        parts = [m for _,m in rocker(angle)]
        assert seated(parts,angle)
        peg = np.linalg.norm(parts[0].vertices[:,:2],axis=1).max()
        for m in parts[1:6]:
            assert np.linalg.norm(m.vertices[:,:2],axis=1).min()*np.cos(np.pi/32)>peg
        assert np.isclose(parts[3].bounds[0,2]-parts[5].bounds[1,2],.02)
        for i in (6,12):
            assert np.isclose(parts[i+2].bounds[1,1],parts[i+1].bounds[0,1])
        assert np.isclose(parts[8].bounds[1,1]+parts[14].bounds[1,1],-3.2)
        assert np.isclose(parts[14].bounds[1,1]-parts[8].bounds[1,1],1.8*np.sin(angle))


def test_precinct():
    counts = Counter(role for role,_ in builder('ojiya')())
    assert counts['ridge']==7 and counts['peg']==51 and counts['shaft']==204
    assert counts['heddle']==1224 and counts['indigo']==counts['ramie']==1224
    assert counts['hashira']==counts['pier']==218 and counts['kusabi']==436
    assert counts['kawara']==26160 and counts['baluster']==252
