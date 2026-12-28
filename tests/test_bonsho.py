import numpy as np
import pytest
from core.architecture import bonsho as b
from core.architecture.timber_monuments import builder


def test_crown():
    parts = list(b.crown())
    keys = [m for r,m in parts if r=='dog']
    beam = dict(parts)['carrier']
    assert beam.is_volume and beam.euler_number==-2
    assert np.isclose(beam.volume,(23-2*.24**2)*.8)

    def locked():
        for r,m in parts:
            if r!='fork':
                continue
            hole = m.vertices[np.isclose(abs(m.vertices[:,1]-10.5),.12)]
            assert len(hole)==8 and m.euler_number==0
            assert all(np.isclose(beam.vertices,v).all(1).any() for v in hole if abs(v[2])==.4)
            if not any(np.allclose(k.bounds[:,:2],[hole.min(0)[:2],hole.max(0)[:2]]) and
                       k.bounds[0,2]<m.bounds[0,2] and k.bounds[1,2]>m.bounds[1,2] for k in keys):
                return False
        return True
    assert locked()
    keys[0].apply_translation([0,0,.4])
    assert not locked()
    keys.pop(0)
    assert not locked()


def test_swing():
    boss = max((m for r,m in b.casting() if r=='boss'),key=lambda m:m.centroid[0])
    for d in np.linspace(-1,1,9):
        stock = list(b.striker(d))
        log = dict(stock)['log']
        assert np.isclose(log.bounds[0,0]-boss.bounds[1,0],1-d)
        for r,m in stock:
            if r=='sling':
                assert np.isclose(m.volume,6*16*.05**2*np.sin(np.pi/16))
    def impact():
        return np.isclose(log.bounds[0,0],boss.bounds[1,0]) and abs(log.centroid[1]-boss.centroid[1])+.34<=.53
    assert impact()
    log.apply_translation([0,.3,0])
    assert not impact()
    with pytest.raises(ValueError):
        list(b.striker(1.01))


def test_suspension():
    stock = [(r,m.bounds.copy()) for r,m in builder('bonsho')() if r in ('saddle','neck','carrier','log','bronze')]
    assert sum(r=='log' for r,m in stock)==2
    saddle = dict(stock)['saddle']
    def seated():
        return all(np.isclose(m[1,1],saddle[0,1]) and m[1,2]>saddle[0,2] and m[0,2]<saddle[1,2]
                   for r,m in stock if r in ('carrier','neck'))
    assert seated()
    dict(stock)['carrier'][:,1] -= .2
    assert not seated()
