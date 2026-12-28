from collections import Counter
import numpy as np
import pytest
from core.architecture.galicia import crown, bay, T
from core.architecture.timber_monuments import builder


def closes(parts):
    # Slice every trapezoid at both radial ends and check the partition.
    for r in (4,5):
        for m,(lo,hi),(a,b) in zip(parts,[(28,28.6),(29.6,30)]+[(28.6,29.6)]*4,
                [(-r*T,r*T)]*2+[(-r*T,-.22),(.32,r*T),(-.22,.22+.08*(r-4)),(.22+.08*(r-4),.32)]):
            x,y,z = m.vertices.T
            if not np.allclose([min(y),max(y)],[lo,hi]):
                return False
            # Key protrudes into eye by 200 mm.
            if not np.allclose([min(x),max(x)],[3.8 if m is parts[-1] else 4,5]):
                return False
            ends = [sorted(z[x==e])[::2] for e in (min(x),max(x))]
            if not np.allclose(ends[0]+np.subtract(*ends[::-1])*(r-min(x))/(5-min(x)),[a,b]):
                return False
    return True


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.08)
def test_damage(part,shift):
    parts = [m for _,m in crown()]
    assert closes(parts)
    parts[part].apply_translation(shift)
    assert not closes(parts)


def test_bearings():
    parts = list(bay(5))
    ribs = [m for role,m in parts if role=='rib']
    seat = dict(parts)['capital']
    for a,b in zip(ribs,ribs[1:]):
        assert np.isclose(np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2),0).sum()==4
    for x,y,z in seat.vertices:
        if y>12.6:
            ends = ribs[-1].bounds[:,0]
            underside = [min(v[1] for v in ribs[-1].vertices if v[0]==e) for e in ends]
            assert y==pytest.approx(np.interp(x,ends,underside))
    pieces = [m for _,m in crown()]
    assert sum(m.volume for m in pieces)==pytest.approx(18*T+.2*(.10+.116)/2)


def test_precinct():
    counts = Counter(r for r,m in builder('galicia')())
    assert counts['post']==counts['key']==168
    assert counts['rib']==2016 and counts['kawara']==12672
