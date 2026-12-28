from collections import Counter
import numpy as np
import pytest
from trimesh.proximity import closest_point_naive
from core.architecture.szekely import portal
from core.architecture.timber_monuments import builder


def fit(parts):
    assert len(parts)==9 and all(m.is_volume for m in parts)
    total = 0
    for i,s in enumerate((-1,1)):
        jamb,knee,lower,upper = parts[4*i:4*i+4]
        for host,peg,base,normal,tangent in (
                (jamb,lower,[4*s,5],[s,0],[0,1]),(parts[-1],upper,[1.5*s,8],[0,1],[s,0])):
            n,t = np.array(normal),np.array(tangent)
            assert np.allclose(peg.bounds,[np.r_[base+.6*n+d*.09,d*.57] for d in (-1,1)])
            for m,d in ((host,1),(knee,-1)):
                path = [(0,.27),(.6,.41),(.6,.09),(.6+d*.09,.09)]
                pts = [np.r_[base+u*n+sign*v*t,z] for u,v in path
                       for sign in (-1,1) for z in (-.41,0,.41)]
                assert closest_point_naive(m,pts)[1].max()<1e-8
        total += jamb.volume+knee.volume+(lower.volume+upper.volume)*.82/1.14
    assert total+parts[-1].volume==pytest.approx(.82*(26+2*1.485))


def test_portal():
    fit([m for _,m in portal()])


@pytest.mark.parametrize('i',range(9))
@pytest.mark.parametrize('axis',range(3))
def test_damage(i,axis):
    parts = [m for _,m in portal()]
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_precinct():
    counts = Counter(r for r,_ in builder('szekely')())
    assert counts['finial']==9 and counts['beam']==27 and counts['knee']==54
    assert counts['peg']==108 and counts['sun']==3240 and counts['shake']>30000
