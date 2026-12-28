from collections import Counter
from math import tau
import numpy as np
import pytest
from core.architecture.asano_haku import saddle, stroke
from core.architecture.timber_monuments import builder


def fit(parts):
    foot,cap,left,right,pin = parts
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert np.allclose(foot.bounds,[[-.83,-3,-.24],[.83,.76,.24]])
    assert np.allclose(cap.bounds,[[-.83,0,-.24],[.83,.44,.24]])
    assert np.allclose(pin.bounds,[[-.18,-.18,-.31],[.18,.18,.31]])
    for s,key in [(-1,left),(1,right)]:
        assert np.allclose(key.centroid,[s*.52,.51,0])
        for x in (s*.38,s*.66):
            for y in (.44,.58):
                for z in (-.09,.09):
                    assert np.linalg.norm(foot.vertices-[x,y,z],axis=1).min()<1e-8
    assert cap.volume == pytest.approx((1.66*.44-.36*.18)*.48-2*.28*.3*.44)
    assert foot.volume == pytest.approx((1.66*3-.36*.18)*.48+2*.28*(.76*.3-.14*.18))


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in saddle()]
    fit(parts)
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_follow():
    lift = []
    for p in np.linspace(0,tau,121):
        cam,lever,head = [m for _,m in stroke(p)]
        # Recover the follower frame independently from its long edges.
        u = np.flatnonzero(np.isclose(lever.edges_unique_length,7.4))[0]
        a,b = lever.vertices[lever.edges_unique[u]]
        x,y,_ = (b-a)*np.sign(b[0]-a[0])/7.4
        assert max(cam.vertices@[-y,x,0]) == pytest.approx(-.25,abs=1e-9)
        assert min(cam.vertices@[x,y,0]) > -3.9
        lift.append(head.bounds[0,1]+1.6)
    assert min(lift)==pytest.approx(0,abs=1e-9) and max(lift)>.32


def test_palace():
    c = Counter(r for r,_ in builder('asano_haku')())
    assert c['foot']==c['capwood']==140 and c['tusk']==280
    assert c['cam']==c['mallet']==70 and c['shaft']==77
    assert c['kawara']==50112 and c['kusabi']==380
