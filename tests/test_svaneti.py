from collections import Counter
import numpy as np
import pytest
from core.architecture.svaneti import socket
from core.architecture.timber_monuments import builder


def fitted(parts):
    sleeper,arm,corbel,heel = parts
    common = np.linalg.norm(sleeper.vertices[:,None]-arm.vertices,axis=2)<1e-8
    if common.sum()!=8:
        return False
    for a,b in [(arm,corbel),(corbel,heel)]:
        if abs(a.bounds[0,1]-b.bounds[1,1])>1e-8:
            return False
        if abs(a.centroid[0]-b.centroid[0])>1e-8 or abs(b.bounds[1,2]-sleeper.bounds[0,2])>1e-8:
            return False
    return True


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('direction',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,direction):
    stock = [m for _,m in socket()]
    assert fitted(stock)
    stock[part].apply_translation(direction*.03)
    assert not fitted(stock)


def test_retention():
    sill,arm,*_ = [m for _,m in socket()]
    tail = .6*(.13+.28)
    assert sill.volume==pytest.approx(.5*(1.6*.8-tail))
    assert arm.volume==pytest.approx(.5*(1.3*.46+tail))
    # At the widest end, any forward travel narrows the available socket.
    head = arm.vertices[np.isclose(arm.vertices[:,2],-3.4)]
    for pull in np.linspace(.001,.6,31):
        assert np.ptp(head[:,0])>2*(.28-.15*pull/.6)


def test_village():
    counts = Counter(role for role,m in builder('svaneti')())
    assert counts['arm']==counts['sleeper']==counts['heel']==112
    assert counts['slate']==10584 and counts['pillar']==152
    assert counts['post']==196 and counts['carving']==1568
