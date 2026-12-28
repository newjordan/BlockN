import numpy as np
import pytest

from core.architecture import BuildRequest
from core.architecture.stave import build_document
from scripts.palace_plates import solid


@pytest.fixture(scope='module')
def church():
    return build_document(BuildRequest(product='stave-church', variant='borgund', detail='presentation',
                                       seed=73, width=22, height=34, depth=40, bays=7)).placements


def bearing(parts):
    masts = [p for p in parts if p.role == 'nave_stave']
    assert len(masts) == 16 and min(p.dimensions[1] for p in masts)>13
    rails = [p for p in parts if p.parameters.get('construction')=='quarter purlin']
    for j in range(1,7):
        bent = [p for p in parts if p.parameters.get('bent')==j]
        pin, = [p for p in bent if p.block_type=='CUBE']
        blades = [solid(p) for p in bent if p.block_type=='MESH']
        assert len(blades)==2
        for b in blades:
            assert b.euler_number==0 and b.is_volume
            assert b.volume == pytest.approx((b.extents[0]*.26-.07**2)*.15)
            rim = b.vertices[np.abs(b.vertices[:,0])<.1]
            assert len(rim)==8
            assert np.allclose(abs(rim[:,:2]-pin.position[:2]),.035)
            assert np.max(abs(rim[:,2]-pin.position[2]))<=.151
            x,y,z = b.vertices[b.vertices[:,1].argmax()]
            assert any(abs(p.position[0]-x)<.001 and abs(p.position[2]-z)<=p.dimensions[2]/2+.001
                       and abs(p.position[1]-p.dimensions[1]/2-y)<.001 for p in rails)
            x,y,z = b.vertices[b.vertices[:,1].argmin()]
            assert any(abs(p.position[0]-x)<.05 and abs(p.position[2]-z)<.16
                       and abs(p.position[1]+p.dimensions[1]/2+.06-y)<.001 for p in masts)


def test_pierced_bents(church):
    bearing(church)
    for tag in ('square oak drift','pierced roof blade','quarter purlin'):
        lost = next(p for p in church if p.parameters.get('construction')==tag)
        with pytest.raises((AssertionError,ValueError)):
            bearing([p for p in church if p is not lost])


def walk(parts):
    for bank in (-1,0,1,2):
        axis = 2 if abs(bank)==1 else 0
        boards = sorted((p.position[axis],p.dimensions[axis]/2) for p in parts
                        if p.parameters.get('bank')==bank)
        assert len(boards)>80
        for (a,h),(b,k) in zip(boards,boards[1:]):
            assert a+h == pytest.approx(b-k)


def test_svalgang(church):
    walk(church)
    loss = [p for p in church if p.parameters.get('bank')==2][40]
    with pytest.raises(AssertionError):
        walk([p for p in church if p is not loss])
    assert sum(p.parameters.get('construction')=='serpent braid' for p in church)>120
