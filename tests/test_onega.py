from collections import Counter
import numpy as np
import pytest
from core.architecture import onega
from core.architecture.timber_monuments import builder


def fits(a,b):
    # Exactly four shared shoulder points define the entire bearing rhombus.
    same = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)<1e-8
    seat = a.vertices[same.any(1) & np.isclose(a.vertices[:,1],a.bounds[:,1].mean())]
    return len(seat)==4 and np.ptp(seat[:,1])<1e-9 and np.isclose(
        np.ptp(seat[:,2]),.4)


@pytest.mark.parametrize('radius,base,n',onega.STAGES)
def test_crown(radius,base,n):
    ring = [m for _,m in onega.crown(radius,base)]
    for i,a in enumerate(ring):
        assert a.is_volume and a.euler_number==2
        assert a.volume==pytest.approx((radius*onega.T+.8)*2*.16-2*.16*np.sqrt(2)*.2)
        pair = [onega.turn(m.copy(),-i) for m in (a,ring[(i+1)%8])]
        assert fits(*pair)


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('piece',[0,1])
def test_saddle_damage(axis,piece):
    pair = [m for _,m in onega.crown(12,0)][:2]
    assert fits(*pair)
    pair[piece].apply_translation(.03*axis)
    assert not fits(*pair)


def test_church():
    counts = Counter(role.removesuffix('Dark') for role,_ in builder('onega')())
    assert counts['caplog']==392 and counts['silllog']==401
    assert counts['spire']==21*4 and counts['drum']==21*96
    assert counts['aspen']+counts['silver']+counts['pearl']==21*14*32
    assert counts['corbel']==96 and counts['mast']==96
