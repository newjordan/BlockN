from collections import Counter
from math import pi, sin
import numpy as np
import pytest
from core.architecture.gion_odori import cage
from core.architecture.timber_monuments import builder


def check(parts):
    sole,*rest = [m for _,m in parts]
    axle,wheel = rest[-2:]
    assert np.allclose(sole.bounds,[[-.86,-.95,-.51],[.86,-.61,.51]])
    assert np.allclose(axle.centroid,0) and np.allclose(wheel.centroid,0)
    for j,s in enumerate((-1,1)):
        blocks = rest[j*17:j*17+16]
        foot = rest[j*17+16]
        assert np.allclose(foot.centroid,[s*.56,-.56,0])
        for a,b in zip(blocks,blocks[1:]+blocks[:1]):
            assert sum(np.min(np.linalg.norm(b.vertices-v,axis=1))<1e-8 for v in a.vertices)==4
        assert sum(m.volume for m in blocks)==pytest.approx(.32*(1.02**2-8*.14**2*sin(pi/8)))
        assert np.isclose(min(m.bounds[0,1] for m in blocks),foot.bounds[1,1])
        assert np.isclose(min(abs(m.bounds[:,0]).min() for m in blocks)-wheel.bounds[1,0],.02)


@pytest.mark.parametrize('index',range(37))
def test_shift(index):
    parts = list(cage())
    check(parts)
    parts[index][1].apply_translation([.03,.02,.04])
    with pytest.raises(AssertionError):
        check(parts)


def test_running_clearance():
    for a in np.linspace(0,2*pi,41):
        parts = list(cage(a))
        check(parts)
        wheel = parts[-1][1]
        assert .579 < wheel.bounds[1,1] <= .580001
        assert np.linalg.norm(wheel.vertices[:,1:],axis=1).min()==pytest.approx(.15)
    assert 5.04*np.cos(pi/96)>4.96


def test_theatre():
    c = Counter(r for r,_ in builder('gion_odori')(.3,-.6))
    assert c['roller']==68 and c['race']==288
    assert c['seat']==648 and c['gallery']==108
    assert c['hashira']==96 and c['kusabi']==192 and c['kawara']==30240
