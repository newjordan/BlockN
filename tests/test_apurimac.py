from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.apurimac import saddle, strand, sag
from core.architecture.timber_monuments import builder


def fits(parts):
    for sign,jaw in zip((-1,1),parts[:2]):
        for a,b,c in product((-1,1),repeat=3):
            for p in ([a*.55,.11*sign,b*.11],[a*.055,sign*.31,b*.25+c*.055]):
                if np.linalg.norm(jaw.vertices-p,axis=1).min()>1e-7:
                    return False
    for s,pin in zip((-1,1),parts[2:]):
        if not np.allclose(pin.bounds,[[-.055,-.31,s*.25-.055],[.055,.43,s*.25+.055]]):
            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in saddle()]
    assert fits(parts)
    parts[index].apply_translation(axis*.03)
    assert not fits(parts)


def test_throat_and_catenary():
    for _,m in list(saddle())[:2]:
        assert m.is_volume and m.volume==pytest.approx(1.1*(.76*.31-.22*.11)-2*.11**2*.31)
    assert -4.04<sag(0)<-4 and sag(24)==sag(-24)==0
    for x in np.arange(24,25.51,.25):
        pts = np.array([strand(x,n) for n in range(3)])
        assert abs(pts[:,1:]).max()+.042<.11
        # Minimum spacing occurs halfway down each straight chord.
        mid = (pts+np.array([strand(x+.25,n) for n in range(3)]))/2
        assert np.linalg.norm(mid[0]-mid[1])>2*.042


def test_bridge():
    c = Counter(r for r,m in builder('apurimac')())
    assert c['bed']==c['lid']==c['anchor']==24 and c['drift']==48
    assert c['hemp']==c['flax']==c['reed']==2880
    assert c['straw']+c['rush']==11264 and c['net']==768
