from collections import Counter
import numpy as np
import pytest
from core.architecture.soribashi import saddle, arc
from core.architecture.timber_monuments import builder


def seated(parts):
    for z,p in [(-4.1,1),(4.1,5)]:
        for x in (-.11,.11):
            for s in (-1,1):
                for h in (-.45,0):
                    lip = [x,h,z+s*.15]
                    for m in (parts[0],parts[p]):
                        if not np.isclose(m.vertices,lip).all(1).any():
                            return False
                if not np.isclose(parts[p].vertices,[x,-.6+.13*x,z+s*.08]).all(1).any():
                    return False
                u = np.sign(x)*.46
                if not np.isclose(parts[p+1].vertices,[u,-.6+.13*u,z+s*.08]).all(1).any():
                    return False
    return True


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('index',[0,1,2,5,6])
def test_displaced(index,axis):
    parts = [m for _,m in saddle()]
    assert seated(parts) and all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx(.45*(.6*9.2-2*.22*.3))
    assert parts[1].volume==pytest.approx(.4*.44*1.8+.22*(.3*.85-.16*.15))
    parts[index].apply_translation(.08*axis)
    assert not seated(parts)


@pytest.mark.parametrize('rise',[5,14])
def test_continuous_deck(rise):
    boards = [m for r,m in arc(0,rise) if r=='board']
    assert boards[0].bounds[0,:2]==pytest.approx([-32-.16*np.sin(2*np.arctan(rise/32)),4])
    assert boards[95].bounds[1,1]==pytest.approx(4+rise+.16)
    for a,b in zip(boards,boards[1:]):
        assert np.allclose(a.vertices[4:],b.vertices[:4])


def test_precinct():
    c = Counter(r for r,_ in builder('soribashi')())
    assert c['saddle']==96 and c['oak']==192 and c['cleat']==192
    assert c['rib']==1536 and c['kawara']==6*4*31*13


@pytest.mark.parametrize('rise',[5,14])
def test_bearing_faces(rise):
    stream = arc(0,rise)
    left,right = [next(stream)[1] for _ in range(2)]
    ribs = [m for role,m in stream if role in ('rib','nuki')]
    for shoe,end in [(left,ribs[:16]),(right,ribs[-16:])]:
        assert shoe.is_volume
        a,b = shoe.vertices[[4,6] if shoe is left else [0,2],:2]
        for m in end:
            for x,y in m.vertices[:4,:2] if shoe is left else m.vertices[4:,:2]:
                assert (x-a[0])*(b[1]-a[1])==pytest.approx((y-a[1])*(b[0]-a[0]))
