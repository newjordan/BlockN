from trimesh.proximity import closest_point_naive
from collections import Counter
import numpy as np
import pytest
from core.architecture.negoro import spoke
from core.architecture.timber_monuments import builder


def fit(parts):
    post,left,right,arm = parts
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert np.allclose(post.bounds,[[-.6,-13,-.6],[.6,2,.6]])
    assert np.allclose(arm.bounds,[[-.32,-.5,-5],[.32,.5,4]])
    assert post.volume == pytest.approx(15*1.44-.64*1.2)
    assert arm.volume == pytest.approx(.64*(9-2*.46*.3))
    for s,key in [(-1,left),(1,right)]:
        assert key.volume == pytest.approx(1.9*.46*.3)
        for x in (-.32,.32):
            for y in (-.23,.23):
                for z in (.6*s,.9*s+.12*x):
                    assert np.linalg.norm(arm.vertices-[x,y,z],axis=1).min()<1e-8
                    assert closest_point_naive(key,[[x,y,z]])[1][0]<1e-8
        assert np.allclose(key.bounds[:,0],[-.95,.95])
        assert np.allclose(key.bounds[:,1],[-.23,.23])
        assert np.allclose(key.bounds[:,2],sorted([s*.6,s*1.014]))


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in spoke()]
    fit(parts)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_mandala():
    counts = Counter(role for role,_ in builder('negoro')())
    assert counts['mast']==counts['cantilever']==16
    assert counts['sen']==32 and counts['shinbashira']==5
    assert counts['kawara']>35000
