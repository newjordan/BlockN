from trimesh.proximity import closest_point_naive
from collections import Counter
from itertools import islice
import numpy as np
import pytest
from core.architecture.hiraizumi import screen, hip
from core.architecture.timber_monuments import builder


def fitted(stock):
    for i,m in enumerate(stock):
        y = .2+(i-1)//2
        lo,hi = m.bounds[:,1]
        if not np.allclose([lo,hi],[y,y+.99] if i else [0,5.4]):
            return False
        r = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
        if not i:
            if not np.isclose(r.max(),.078):
                return False
        elif i%2:
            if not np.allclose(sorted(r),[.08]*32+[.2]*32):
                return False
        elif not np.allclose(sorted(r),np.repeat(np.hypot([.2*np.cos(np.pi/16),.34],.038),4)):
            return False
    return True


@pytest.mark.parametrize('part',range(11))
@pytest.mark.parametrize('delta',.02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    stock = [m for _,m in islice(screen(.37),11)]
    assert fitted(stock)
    stock[part].apply_translation(delta)
    assert not fitted(stock)


def test_turn():
    assert .078 < .08*np.cos(np.pi/16)
    for angle in np.linspace(0,np.pi/2,91):
        stock = [m for _,m in islice(screen(angle),11)]
        assert fitted(stock)
        for drum,arm in zip(stock[1::2],stock[2::2]):
            assert drum.euler_number==0 and drum.is_volume
            assert drum.volume==pytest.approx(8*np.sin(np.pi/8)*(.2**2-.08**2)*.99)
            assert np.count_nonzero(abs(closest_point_naive(drum,arm.vertices)[1])<1e-7)==4


def test_roof():
    for radius,throat in [(10.6,4.4),(7,.16)]:
        tiles = [m for _,m in islice(hip(radius,10,throat),3072)]
        assert sum(m.volume for m in tiles)==pytest.approx(.17*4*(radius*(radius+8)-throat*(throat+8)))


def test_sanctuary():
    c = Counter(r for r,m in builder('hiraizumi')())
    assert (c['walk'],c['pin'],c['fixed'],c['swing'],c['post'],c['bracket'])==(9,144,432,288,469,576)
