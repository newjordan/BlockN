from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.zulawy import knee
from core.architecture.timber_monuments import builder


def fits(parts):
    def has(m,p):
        return np.any(np.all(np.isclose(m.vertices,p),axis=1))
    for end in range(2):
        stock,a,b,key = parts[4*end:4*end+4]
        def local(x,y,z):
            return (5-y,5-x,z) if end else (x,y,z)
        for m,faces in [(stock,(-.32,.32)),(a,(-.21,-.07)),(b,(.07,.21)),(key,(-.45,.45))]:
            for x,z in product([-.2,-.1],faces):
                if not all(has(m,local(x,y,z)) for y in (3.34,3.46+.12*z)):
                    return False
        for y,z in product([3.2,3.6],[-.26,.26]):
            if not has(parts[-1],local(0,y,z)):
                return False
    return True


@pytest.mark.parametrize('index',range(9))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(index,shift):
    parts = [m for _,m in knee()]
    assert fits(parts)
    parts[index].apply_translation(shift)
    assert not fits(parts)


def test_joint():
    parts = [m for _,m in knee()]
    assert all(m.is_volume for m in parts)
    assert np.isclose(sum(m.volume for m in parts),
                      .36*.64*(5+2.14)+.4*1.6*.52+2*.1*.12*(.9-.64))
    for i in (3,7):
        m = parts[i]
        m.vertices[:,2] *= -1
        m.invert()
        assert not fits(parts)
        m.vertices[:,2] *= -1
        m.invert()


def test_palace():
    counts = Counter(r for r,m in builder('zulawy')())
    assert counts['king']==67
    assert counts['brace']==counts['lintel']==counts['stock']==536
    assert counts['tongue']==2144 and counts['key']==1072
    assert counts['kawara']+counts['ridge']==66*(610+24)
    assert counts['board']==15*80
