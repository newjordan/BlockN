from collections import Counter
import numpy as np
import pytest
from core.architecture.zafimaniry import corner, carving
from core.architecture.timber_monuments import builder


def seated(parts):
    for i in (1,3):
        key = parts[i].vertices
        for part,mask in [(parts[0],key[:,i-1]<.4),(parts[i+1],key[:,i-1]>.4)]:
            if not all(np.linalg.norm(part.vertices-p,axis=1).min()<1e-7 for p in key[mask]):
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(5))
def test_damage(axis,index):
    parts = [m for _,m in corner(8)]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_cut():
    for h in (6,8,12):
        pieces = [m for _,m in corner(h)]
        assert all(m.is_volume for m in pieces)
        assert sum(m.volume for m in pieces)==pytest.approx((.8**2+2*.8*.4)*h)
        plank = carving(h)
        assert plank.is_volume and plank.volume<.8*.4*h
        assert np.count_nonzero(np.isclose(plank.vertices[:,2],-.06))==h


def test_precinct():
    c = Counter(r for r,m in builder('zafimaniry')())
    assert c['heart']==20 and c['spline']==c['leaf']==40
    assert c['plank']==260 and c['inlay']==7680 and c['thatch']==7020
    assert c['ridge']==5 and c['horn']==20 and c['approach']==45
