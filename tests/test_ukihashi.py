import numpy as np
import pytest
from core.architecture import ukihashi as u
from core.architecture.timber_monuments import builder


def test_captive_pin():
    parts = list(u.hinge(.2,1))
    eyes = [m for r,m in parts if r in ('fork','tongue')]
    assert len(eyes)==3 and all(m.is_volume and m.euler_number==0 for m in eyes)
    def fitted():
        pins = [m for r,m in parts if r=='axle']
        if len(pins)!=1:
            return False
        pin = pins[0]
        for m in eyes:
            radius = np.linalg.norm(m.vertices[:,1:]-pin.centroid[1:],axis=1)
            if radius.min()<pin.extents[1]/2 or not np.all(pin.bounds[:,0]*[-1,1]>m.bounds[:,0]*[-1,1]):
                return False
        return True
    assert fitted()
    parts[0][1].apply_translation([0,.02,0])
    assert not fitted()
    parts.pop(0)
    assert not fitted()


@pytest.mark.parametrize('tide',[-1,0,1])
def test_rigid_span(tide):
    parts = list(u.gangway(tide))
    pins = [m.centroid.copy() for r,m in parts if r=='axle']
    assert len(pins)==4
    deck = next(m for r,m in u.quay(tide) if r=='wharf')
    def aligned():
        return all(np.isclose(np.linalg.norm(a-b),20) and np.isclose(b[1]+.4,deck.bounds[1,1])
                   and np.isclose(b[2]+.1,deck.bounds[0,2]) for a,b in zip(pins[::2],pins[1::2]))
    assert aligned()
    deck.apply_translation([0,.2,0])
    assert not aligned()
    deck.apply_translation([0,-.2,0])
    pins[1][2] += .3
    assert not aligned()


def test_limits():
    with pytest.raises(ValueError):
        next(builder('ukihashi')(1.1))
