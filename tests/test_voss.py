from collections import Counter
import numpy as np
import pytest
from core.architecture.voss import saddle, truss
from core.architecture.timber_monuments import builder


def seated(parts):
    for s,m in zip((-1,1),parts[:2]):
        x,y,z = m.vertices.T
        inside = (abs(x)<.3)&(abs(y-23)<.29)
        if inside.sum()!=8 or not (np.allclose(abs(x[inside]),.18) and
                np.allclose(abs(y[inside]-23),.18) and np.allclose(np.unique(z),sorted([0,.48*s]))):
            return False
    for s,m in zip((-1,1),parts[2:]):
        x,y,z = m.vertices.T
        if not (np.allclose(abs(x),.18) and np.allclose(abs(z),.82) and
                np.allclose(y,23+np.where(np.arange(8)%4<2,-.18 if s<0 else .15*z,
                                         .15*z if s<0 else .18))):
            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.06)
def test_damage(index,shift):
    parts = [m for _,m in saddle()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_saddle():
    a,b,h,t = [m for _,m in saddle()]
    assert a.volume+b.volume+(.36**2)*.96 == pytest.approx(4*.8*.96)
    assert h.volume+t.volume == pytest.approx(.36**2*1.64)
    assert np.allclose(h.vertices[[2,3,6,7]],t.vertices[[0,1,4,5]])
    t.apply_transform(np.diag([-1,1,-1,1]))
    assert not seated([a,b,h,t])


def test_vault():
    chords = [m.vertices for role,m in truss() if role=='chord']
    for side in (chords[:14],chords[14:]):
        for a,b in zip(side,side[2:]):
            assert np.allclose(a[4:],b[:4]) or np.allclose(a[:4],b[4:])
    counts = Counter()
    seats,beds = set(),set()
    for role,m in builder('voss')():
        counts[role]+=1
        if role in ('purlin','deck'):
            face = m.vertices[[2,6] if role=='purlin' else [0,4],:2]
            (seats if role=='purlin' else beds).add(tuple(face.round(6).flat))
    assert len(seats)==14 and seats<=beds
    assert counts['web']==700 and counts['chord']==700 and counts['heel']==25
    assert counts['kawara']==12240 and counts['crown']==2448
