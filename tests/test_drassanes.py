from collections import Counter
import numpy as np
import pytest
from core.architecture.drassanes import pendant
from core.architecture.timber_monuments import builder


def seated(parts):
    tie,left,right,post = parts
    def has(m,p):
        return np.any(np.all(np.isclose(m.vertices,p),axis=1))
    for s in (-1,1):
        for z in (-.32,.32):
            for y in (16,16.9):
                if not all(has(m,[s*.46,y,z]) for m in (tie,post)):
                    return False
        for w in (.14,.36):
            for m,r in ((post,.32),(left if s<0 else right,1)):
                for z in (-r,r):
                    for y in (16,15.62+s*.18*z):
                        if not has(m,[s*w,y,z]):
                            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in pendant()]
    assert seated(parts)
    parts[index].apply_translation(axis*.03)
    assert not seated(parts)


def test_opposed_extraction():
    tie,l,r,p = [m for _,m in pendant()]
    assert tie.volume == pytest.approx(.9*(25*1.02-.92*.64))
    assert p.volume == pytest.approx(9.1*1.44+.64*(2.05*.92-.44*.38))
    for s,m in [(-1,l),(1,r)]:
        assert m.volume == pytest.approx(.22*.38*2)
        for d in np.linspace(0,1.52,77):
            x,y,z = (m.vertices-[0,0,s*d]).T
            assert min(y-.18*s*z)>=15.62+.18*d-1e-9 and max(y)==16
        assert max(s*z)<-.51


def test_slip_clearance():
    for role,m in builder("drassanes")():
        if role in ("frame","strake") and abs(m.centroid[0])>10:
            assert 12.85<abs(m.vertices[:,0]).min() and abs(m.vertices[:,0]).max()<19.15


def test_arsenal():
    counts = Counter(role for role,m in builder('drassanes')())
    assert counts['pendant']==9 and counts['tusk']==18 and counts['mast']==36
    assert counts['rib']==432 and counts['kawara']==18360
    assert counts['frame']==5040 and counts['strake']==2520
