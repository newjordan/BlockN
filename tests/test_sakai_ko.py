from collections import Counter
from itertools import product
from math import tan
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix as rotation
from core.architecture.sakai_ko import drum, PITCH
from core.architecture.timber_monuments import builder


def seated(parts):
    for m,(lo,hi) in zip(parts,[(0,.26),(.26,.52),(-.14,.77)]):
        points = set(map(tuple,m.vertices.round(7)))
        for sign,y,z in product((-1,1),(lo,hi),(2.61,2.83)):
            if (round(sign*.38*z*tan(PITCH/2),7),y,z) not in points:
                return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('delta',.02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    parts = [m for _,m in drum(0)][:3]
    assert seated(parts)
    parts[part].apply_translation(delta)
    assert not seated(parts)


@pytest.mark.parametrize('stop',range(4))
def test_apertures(stop):
    stock = list(drum(stop))
    def slots(role):
        return {round(np.arctan2(x,z)/PITCH)%48:m for r,m in stock if r==role
                for x,_,z in [m.center_mass]}
    assert 48-len(slots('screen').keys()|slots('vane').keys())==8*(3-stop)
    for i,dog in slots('dog').items():
        joint = [slots('bed')[i],slots('race')[i],dog]
        for m in joint:
            m.apply_transform(rotation(-i*PITCH,[0,1,0]))
        assert seated(joint)
        assert sum(m.volume for m in joint)==pytest.approx(5*tan(PITCH/2)*.52+dog.volume*.39/.91)


def test_palace():
    c = Counter(r for r,m in builder('sakai_ko')())
    assert (c['dog'],c['mast'],c['post'],c['kawara'])==(104,52,456,4*31*(19*13+13*9))
