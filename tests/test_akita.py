from collections import Counter
import numpy as np
import pytest
from core.architecture.akita import socket
from core.architecture.timber_monuments import builder


def seated(parts):
    for i,(m,lo,hi,r) in enumerate(zip(parts,[ -18,0,-.7,-.6,-.81,-.6,.7],
            [0,14,.7,.6,-.7,.6,.81],[.16,.16,.23,.266,.27,.248,.27])):
        radii = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
        inner = {0:0,1:0,3:.248,5:.23}.get(i,.16)
        if not np.allclose([radii.min(),radii.max(),*m.bounds[:,1]],[inner,r,lo,hi]):
            return False
    return True


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(i,delta):
    parts = [m for _,m in socket(18)]
    assert seated(parts)
    parts[i].apply_translation(delta)
    assert not seated(parts)


def test_cross_wrap():
    shaft,tip,sleeve,over,lower,under,upper = [m for _,m in socket(18)]
    for m,hand in [(over,-1),(under,1)]:
        x,y,z = m.vertices[::4].T
        assert np.diff(np.unwrap(np.arctan2(z,x))) == pytest.approx(hand*np.pi/8)
        assert np.diff(y)==pytest.approx(1.125/48)
    # Filled sleeve and both end stops recover full polygonal stock.
    for m,r in [(lower,.27),(upper,.27),(sleeve,.23)]:
        assert m.volume/m.extents[1]+shaft.volume/18 == pytest.approx(8*r*r*np.sin(np.pi/8))


def test_avenue():
    counts = Counter(r for r,_ in builder('akita')())
    assert counts['sleeve']==21 and counts['branch']==168
    assert counts['seal']==counts['cord']==1008
    assert counts['kawara']==15600 and counts['pillar']==68
