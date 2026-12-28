from collections import Counter
import numpy as np
import pytest
from trimesh.proximity import closest_point_naive
from core.architecture.pagaruyung import bent
from core.architecture.timber_monuments import builder


def fit(parts,b):
    rib = parts[0]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert np.allclose(rib.bounds,[[-.24,0,-b-2],[.24,.8,b+2]])
    for p,fork,key in zip(range(-b,b+1,4),parts[1::2],parts[2::2],strict=True):
        assert np.allclose(fork.bounds,[[-.5,-8,p-.5],[.5,.8,p+.5]])
        assert np.allclose(key.bounds,[[-.86,.27,p-.13],[.86,.5588,p+.13]])
        for s in (-1,1):
            x = s*.24
            points = [[x,y,p+dz] for y in (.27,.49+.08*x) for dz in (-.13,.13)]
            for m in (fork,rib,key):
                assert closest_point_naive(m,points)[1].max()<1e-8
    n = b//2+1
    assert sum(m.volume for m in parts)==pytest.approx(n*(8+.52*.8+.72*.22*.26)+.48*.8*(2*b+4))


@pytest.mark.parametrize('b',[4,8,12])
def test_bent(b):
    fit([m for _,m in bent(b)],b)


@pytest.mark.parametrize('index',range(15))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in bent(12)]
    parts[index].apply_translation(.06*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,12)


def test_precinct():
    counts = Counter(role for role,_ in builder('pagaruyung')())
    assert counts['tusk']==24*7+16*5+8*3
    assert counts['horn']==6 and counts['tip']==8
    assert counts['stilt']==168 and counts['ijuk']==13800
