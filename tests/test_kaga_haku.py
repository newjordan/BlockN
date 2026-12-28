from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kaga_haku import rocker, drive
from core.architecture.timber_monuments import builder


def seated(parts):
    lever,arbor,key = [set(map(tuple,m.vertices.round(6))) for m in parts[:3]]
    for i,j,k in product((-1,1),repeat=3):
        x,z = i*.06,k*.07
        if ((x,j*.48,z) not in key or (x,j*.35,z) not in lever or
            (x,j*.16,z) not in arbor or (i*.16,j*.16,k*.24) not in lever):
            return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('delta',.02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    parts = [m for _,m in rocker()]
    assert seated(parts)
    parts[part].apply_translation(delta)
    assert not seated(parts)


def test_eye():
    arm,shaft,key,_ = [m for _,m in rocker()]
    assert all(m.is_volume for m in (arm,shaft,key))
    assert np.isclose(arm.volume+shaft.volume+key.volume,5.7*.7*.48+.32**2*.62+.12*.14*.26)


def test_cam_cycle():
    heights = []
    for a in np.linspace(0,2*np.pi,97):
        cam,arm,_,_,hammer = [m for _,m in drive(a)]
        normal = arm.facets_normal[arm.facets_normal[:,1].argmax()]
        gap = cam.vertices@normal
        assert abs(gap.min()-.35)<1e-10
        assert -3<cam.vertices[gap.argmin()]@[normal[1],-normal[0],0]<0
        heights.append(hammer.bounds[0,1]+2.2)
    assert min(heights)==pytest.approx(.95)
    assert max(heights)>1.29


def test_precinct():
    c = Counter(r for r,m in builder('kaga_haku')())
    assert (c['cam'],c['key'],c['post'],c['kawara'])==(40,40,544,41688)
