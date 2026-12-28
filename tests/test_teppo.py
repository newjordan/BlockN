from collections import Counter
import numpy as np
import pytest
from core.architecture.teppo import rocker, gate, bed
from core.architecture.timber_monuments import builder


def seated(parts):
    pin = parts[-1]
    center = pin.bounds.mean(0)
    if not np.allclose(pin.bounds[:,2],[-.61,.61]):
        return False
    for m,z in zip(parts,[-.36,.36,0]):
        if not np.isclose(m.bounds[:,2].mean(),z):
            return False
        r = np.linalg.norm(m.vertices[:,:2]-center[:2],axis=1)
        if np.isclose(r,.142).sum()!=64:
            return False
    return True


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('angle',[0,.3,.6])
@pytest.mark.parametrize('part',range(4))
def test_pivot_damage(axis,angle,part):
    joint = [m for _,m in rocker(angle)]
    assert all(m.is_volume for m in joint) and seated(joint)
    joint[part].apply_translation(.03*axis)
    assert not seated(joint)


def test_release():
    heights = []
    for angle in np.linspace(0,.6,13):
        stock = list(gate(angle))
        logs = np.array([m.bounds[:,1] for r,m in stock if r=='stoplog'])
        assert np.allclose(logs[:-1,1],logs[1:,0])
        heights.append(logs[0,0])
        for r,m in stock:
            if r=='rope':
                ends = m.vertices[m.vertex_degree==12]
                assert np.isclose(np.linalg.norm(ends[0]-ends[1]),3)
                assert np.isclose(ends[:,1].min(),logs[-1,1])
    assert heights[0]==0 and heights[-1]>1 and min(np.diff(heights))>0


def test_flight():
    assert bed(9)==bed(-9)+3
    c = Counter(r for r,m in builder('teppo')())
    assert c['fork']==20 and c['pin']==c['lever']==10 and c['stoplog']==50
    assert c['lining']==2400 and c['hinoki']==35 and c['kawara']==11200
