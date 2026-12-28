from collections import Counter
from math import pi, cos, sin
import numpy as np
import pytest
from core.architecture.chachapoyas import crown
from core.architecture.timber_monuments import builder


def closed(beams):
    for i,m in enumerate(beams):
        a = i*pi/4
        x = m.vertices@[cos(a),0,-sin(a)]
        z = m.vertices@[sin(a),0,cos(a)]
        y = m.vertices[:,1]
        seat = np.isclose(y,6.4)
        if seat.sum()!=8 or not np.allclose(sorted(x[seat]),np.repeat([-.92,-.40,.40,.92],2)):
            return False
        if not np.allclose(abs(z[seat]-1.6),.1):
            return False
    return True


@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    beams = [m for _,m in crown()]
    assert closed(beams)
    beams[index].apply_translation(.025*axis)
    assert not closed(beams)


def test_rhombus():
    # All four corners of each crossing fall on both horizontal seats.
    beams = [m for _,m in crown()]
    for i,m in enumerate(beams):
        assert m.is_volume
        removed = 2*.52*(.32-.30*.66)*.2
        assert np.isclose(m.volume,6.84*.64*.2-removed)
        for edge in (1.5,1.7):
            for other in (1.5,1.7):
                x = (other-edge*cos(pi/4))/sin(pi/4)
                assert .4<x<.92
                assert -.92<x*cos(pi/4)-edge*sin(pi/4)<-.4


def test_village():
    counts = Counter(role for role,_ in builder('chachapoyas')())
    assert counts['earth']==counts['sun']==40
    assert counts['riser']==counts['column']==80
    assert counts['straw']+counts['reed']==19440
    assert counts['bench']==210 and counts['rafter']==480
