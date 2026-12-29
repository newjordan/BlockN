from collections import Counter
import numpy as np
import pytest
import trimesh
from core.architecture.jinju_yudeung import davit, members, boat
from core.architecture.timber_monuments import builder


def fit(parts):
    pile,boom,peg = parts
    for s in (-1,1):
        for m in (pile,boom):
            points = [[s*.41,8.23,12],[s*.11,7.83,11.6],[s*.26,8.44,12]]
            assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
        for m in (boom,peg):
            points = [[s*.26,8.02,12.089],[s*.26,8.02,11.929],[s*.26,8.1,12]]
            assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    for m in (pile,peg):
        points = [[0,8.02,12.08],[0,8.02,11.92]]
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    assert np.allclose(peg.bounds[:,0],[-.84,.84])


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in davit()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_draw_and_stock():
    parts = [m for _,m in davit()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        1.2**2*10.2+1.2*.84*5+2*.3*.84*.28+.48*.16**2)
    v = parts[-1].vertices
    v[:,2] -= .009*np.isin(abs(v[:,0]),[.18,.34])
    with pytest.raises(AssertionError):
        fit(parts)


def test_suspension():
    boom = dict(davit())['boom']
    lines = [m for r,m in boat() if r=='rope']
    seats = [m for r,m in boat() if r=='yoke']
    for x,line,seat in zip((-2.7,2.7),lines,seats,strict=True):
        assert np.allclose(line.centroid[[0,2]],[x,17])
        assert line.bounds[1,1]==boom.bounds[0,1]
        assert line.bounds[0,1]==seat.bounds[1,1]
        assert seat.bounds[0,1]==pytest.approx(1.25+1.42*.6**4+1.03)


def test_river():
    assert builder('jinju_yudeung') is members
    c = Counter(r for r,m in members())
    assert c['pile']==c['peg']==c['boom']==c['rope']==80
    assert c['spire']==5 and c['mast']==224 and c['frame']==672
    assert c['keel']==800 and c['amber']+c['silk']==680
    assert c['kawara']==18176
