from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.ambohimanga_kianja import fork
from core.architecture.timber_monuments import builder


def check(parts):
    for m,stations in zip(parts,[(-.65,-.36,.36,.65),(-.36,0),(0,.36),(-.91,.91)],strict=True):
        for x,z in product((-.15,.15),stations):
            for y in (-.14,.14+.08*z):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_shift(i,d):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        check(parts)


@pytest.mark.parametrize('rise',[4,6,8])
def test_stock(rise):
    parts = [m for _,m in fork(rise)]
    check(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        2.1*(14.8*1.3-1.6*.72)+.84*.72*(rise+.8)+.3*.28*.52)
    for s,m in zip((-1,1),parts[1:3]):
        x,y,z = m.vertices.T
        assert max(abs(x-.625*s*y))==pytest.approx(.42)


def test_court():
    counts = Counter(r for r,m in builder('ambohimanga_kianja')())
    assert counts['fork']==counts['key']==counts['horn']==counts['mate']==14
    assert counts['straw']+counts['reed']+counts['ochre']==15456
    assert counts['mat']==408 and counts['king']==35
