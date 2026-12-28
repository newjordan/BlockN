from collections import Counter
import numpy as np
import pytest
from core.architecture import nejimon
from core.architecture.timber_monuments import builder


def engaged(parts):
    nut, follower, lead, shaft, drive, bar = parts
    def points(m):
        return set(map(tuple,m.vertices.round(6)))
    bore = {(x,y,z) for x,y,z in points(drive) if abs(x)==.08}
    return (points(follower)<=points(lead) and
            np.allclose(nut.bounds, [[-1,follower.bounds[0,1]-.24,-1],[1,follower.bounds[1,1],1]]) and
            np.allclose(shaft.bounds,[[-.45,0,-.45],[.45,16,.45]]) and
            bore=={(x,y,np.sign(z)*.3) for x,y,z in points(bar)})


@pytest.mark.parametrize('index',range(6))
def test_damage(index):
    parts = [m for _,m in nejimon.jack(32)]
    assert engaged(parts)
    parts[index].apply_translation([.02,0,0])
    assert not engaged(parts)


@pytest.mark.parametrize('stop',range(65))
def test_pitch(stop):
    nut,follower,lead,shaft,drive,bar = [m for _,m in nejimon.jack(stop)]
    assert nut.bounds[0,1]==pytest.approx(.6+.15*stop)
    # Both flanks of the female thread coincide with consecutive male lands.
    start = 48+12*stop
    land = lead.vertices.reshape(-1,4,3)
    expected = np.concatenate((land[start:start+97,[3,2]],land[start+48:start+145,[1,0]]),axis=1)
    assert np.allclose(expected,follower.vertices.reshape(-1,4,3))
    assert np.argmax(bar.extents)==(0 if stop%2 else 2)


def test_castle():
    stock = list(builder('nejimon')())
    c = Counter(r for r,m in stock)
    assert c['shinbashira']==4 and c['nut']==c['lead']==c['handbar']==4
    assert c['carrier']==2 and c['binder']==15 and c['webbrace']==32
    nuts = [m for r,m in stock if r=='nut']
    for r,b in stock:
        if r=='carrier':
            seats = [m for m in nuts if abs(m.centroid[0]-b.centroid[0])<.01]
            assert len(seats)==2
            for m in seats:
                assert m.bounds[0,1]==pytest.approx(b.bounds[0,1])
                assert min(abs(m.bounds[:,2]))==pytest.approx(b.bounds[1,2])
