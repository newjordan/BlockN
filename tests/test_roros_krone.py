from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.roros_krone import joint, facet, members
from core.architecture.timber_monuments import builder


def fit(beam,knee,left,right,stave):
    def corner(mesh,*p):
        assert np.linalg.norm(mesh.vertices-p,axis=1).min()<1e-8
    for x,z,y in product((3.5,4.6),(-.21,.21),(0,1)):
        for m in (beam,knee):
            corner(m,x,y,z)
    for pin,a in [(left,3.75),(right,4.21)]:
        for x,y,z in product((a,a+.14),(.4,.54),(-.48,-.21,0,.21,.48)):
            yy = y if z else y+.025
            corner(pin,x,yy,z)
            if abs(z)<=.21:
                corner(knee,x,yy,z)
            if z:
                corner(beam,x,y,z)
    for x,z in product((7,8),(-.48,.48)):
        corner(beam,x,.25,z)
    assert np.allclose(stave.bounds,[[7,-24,-.49],[8,.25,.49]])
    for z,y in product((-.21,.21),(-3,-2.55)):
        corner(knee,7,y,z)


def stock():
    return [m for _,m in joint()]+[next(facet(24))[1]]


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = stock()
    fit(*parts)
    parts[part].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(*parts)


def test_draw_and_volume():
    beam,knee,a,b,stave = stock()
    assert beam.volume==pytest.approx(5.35*.96-1.1*.42-2*.14**2*.54)
    assert knee.volume==pytest.approx((4*1.1-2*.14**2)*.42)
    assert a.volume+b.volume==pytest.approx(2*1.36*.14**2)
    a.vertices[a.vertices[:,2]==0,1] -= .025
    with pytest.raises(AssertionError):
        fit(beam,knee,a,b,stave)


def test_procession():
    assert builder('roros_krone') is members
    counts = Counter(r for r,m in members())
    assert counts['hook']==counts['knee']==counts['stave']==84
    assert counts['pin']==168 and counts['needle']==7
    assert counts['scale']+counts['tar']+counts['snow']==84*52*12+6*96+1
    assert counts['post']==60 and counts['prow']==504
