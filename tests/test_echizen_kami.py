from collections import Counter
import numpy as np
import pytest
from core.architecture.echizen_kami import wheel,latch
from core.architecture.timber_monuments import builder


def lock(stop):
    drive,*teeth = [m for _,m in wheel(stop)]
    dog,low,high,front,back = [m for _,m in latch()]
    return [drive,teeth[-1-stop],dog,low,high,front,back]


def seated(parts):
    drive,face,dog,low,high,front,back = [m.bounds for m in parts]
    return np.allclose([drive[0,2],face[1,1],face[1,0],face[0,2],
                        dog[0,0],dog[0,1],dog[1,1],dog[0,2],dog[1,2]],
                       [face[0,2],dog[0,1],.84,2.52,.7,low[1,1],high[0,1],back[1,2],front[0,2]]) and all(
        np.allclose(m[:,0],[.95,1.4]) for m in (low,high,front,back)) and np.allclose(
        [drive.mean(0)[:2],[face[0,1],face[1,2]],low[0,1:],high[1,1:],front[:,1],back[:,1]],
        [[0,0],[-.62*np.sin(np.pi/12),2.84],[-.1,2.5],[.175,2.88],[0,.075],[0,.075]],atol=1e-8)


@pytest.mark.parametrize('index',range(7))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,shift):
    parts = lock(0)
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_index():
    for i in range(24):
        assert seated(lock(i))
        drive,*teeth = [m for _,m in wheel(i)]
        # Inner vertices lie on the four rotating square flats.
        for tooth in teeth:
            v = tooth.vertices[:4,:2]
            c,s = np.cos(i*np.pi/12),np.sin(i*np.pi/12)
            assert np.allclose(abs(v@[[c,-s],[s,c]]).max(1),.15)
        assert next(latch(.2))[1].bounds[0,0] > max(m.bounds[1,0] for m in teeth)


def test_fan():
    c = Counter(role for role,m in builder('echizen_kami')())
    assert c['drive']==c['dog']==85 and c['bearing']==170
    assert c['tooth']==c['heel']==1020 and c['reed']==6120
    assert sum(c[k] for k in ('paper','madder','indigo','gold'))==1020
