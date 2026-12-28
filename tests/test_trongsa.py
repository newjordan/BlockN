from collections import Counter
import numpy as np
import pytest
from core.architecture.trongsa import course, lock, crossing, ROWS
from core.architecture.timber_monuments import builder


def fits(parts):
    for n in range(1,6):
        z = -24 if n%2 else -19
        key = parts[5+n]
        for side in (-1,1):
            beam = parts[n-(side<0)]
            for depth,r in ((0,.18),(.28,.2808)):
                for sign in (-1,1):
                    for m,width in ((key,7),(beam,.55)):
                        if not np.isclose(m.vertices,[width,n-6+side*depth,z+sign*r]).all(1).any():
                            return False
    return True


@pytest.mark.parametrize('index',range(11))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,delta):
    parts = [course(n) for n in range(6)]+[lock(n) for n in range(1,6)]
    assert fits(parts)
    parts[index].apply_translation(delta)
    assert not fits(parts)


def test_socket_conservation():
    removed = 0
    for n in range(6):
        m = course(n)
        assert m.is_volume
        removed += (16+n)*1.1-m.volume
    keys = [lock(i) for i in range(1,6)]
    assert all(m.is_volume for m in keys)
    assert removed==pytest.approx(sum(m.volume for m in keys)*1.1/14)


def test_span_bearings():
    spans = [m for r,m in crossing() if r=='span']
    assert len(spans)==len(ROWS)
    for x,m in zip(ROWS,spans):
        a,b = course(5).apply_translation([x,0,0]).bounds
        c,d = m.bounds
        assert a[0]<c[0]<d[0]<b[0] and b[1]==c[1]
        assert b[2]-c[2]==12 and d[2]==-c[2]


def test_citadel():
    c = Counter(r for r,m in builder('trongsa')())
    assert all(c[f'arm{i}']==42 for i in range(6))
    assert all(c[f'lock{i}']==6 for i in range(1,6))
    assert c['ridge']==3 and c['tread']==144 and c['pillar']==288
