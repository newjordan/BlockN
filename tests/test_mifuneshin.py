from math import pi
import numpy as np
import pytest
from core.architecture import mifuneshin as boat
from core.architecture.timber_monuments import builder


def test_double_shear():
    stock = list(boat.truss())
    assert all(m.is_volume for _,m in stock)
    eyes = [m for _,m in stock if m.euler_number==0]
    keys = [m for r,m in stock if r=='drawkey']
    def seated():
        return len(keys)==1 and len(eyes)==3 and all(
            np.allclose(keys[0].bounds[:,:2],m.vertices[[4,6],:2]) and
            keys[0].bounds[0,2]<m.bounds[0,2]<m.bounds[1,2]<keys[0].bounds[1,2]
            for m in eyes)
    assert seated()
    keys[0].apply_translation([0,0,.32])
    assert not seated()
    keys.clear()
    assert not seated()


@pytest.mark.parametrize('angle',[0,pi/4,pi/2])
def test_fold(angle):
    parts = list(boat.apron(angle))
    assert sum(r=='bridgeplate' for r,_ in parts)==int(angle==0)
    beams = [m for r,m in parts if r=='spar']
    boards = [m for r,m in parts if r=='apronboard']
    normal = [0,np.cos(angle),np.sin(angle)]
    def supported():
        return all(np.isclose((b.vertices@normal).min(),(s.vertices@normal).max())
                   for b in boards for s in beams)
    assert len(boards)==19 and len(beams)==7 and supported()
    boards[3].apply_translation([0,.2,.2])
    assert not supported()
    with pytest.raises(ValueError):
        next(builder('mifuneshin')(2))


def test_rib_bearings():
    ribs = [m for r,m in boat.hull() if r=='ribwall']
    assert len(ribs)==23
    def aligned():
        return all(np.allclose(m.bounds[1,1:],[-3.6,z+.26]) for m,z in zip(ribs,range(-22,23,2)))
    assert aligned()
    ribs[9].apply_translation([0,-.1,0])
    assert not aligned()
