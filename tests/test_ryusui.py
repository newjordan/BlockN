from collections import Counter
import numpy as np
import pytest
from core.architecture.ryusui import collar, sweep, sector, BED
from core.architecture.timber_monuments import builder


def closed(ring):
    return all(np.allclose(l.vertices[1::2],r.vertices[::2],atol=1e-8,rtol=0)
               for l,r in zip(ring,ring[1:]))


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('piece',[7,8,9,35,36,37])
@pytest.mark.parametrize('station',[-95.4,95.4])
def test_split_collar(station,piece,axis):
    ring = [m for _,m in sweep(collar(station))]
    assert closed(ring)
    ring[piece].apply_translation(axis*.045)
    assert not closed(ring)


def test_fall_and_bearing():
    for i in range(-80,80):
        x = i*1.2
        left,right = [m.vertices for _,m in sweep([('bed',sector(a,1.2,20,2.18,2)) for a in (x,x+1.2)])]
        assert np.allclose(left[4:],right[:4])
        assert np.allclose(left[:4,1]-left[4:,1],.018)
        base = list(collar(x+.6))[22][1]
        assert np.allclose(base.vertices[[0,1,4,5],1],BED)


def test_viaduct():
    counts = Counter(role for role,m in builder('ryusui')())
    assert counts['mast']==330 and counts['brace']==640
    assert counts['stave']==6560 and counts['drive']==320
    assert counts['hoop']==6240 and counts['walk']==6400
