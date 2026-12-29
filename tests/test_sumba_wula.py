from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sumba_wula import frame, field, CORNERS
from core.architecture.timber_monuments import builder


def check(parts):
    def corners(m,x,y,z):
        for p in product(x,y,z):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9
    for i,(x,z) in enumerate(product(CORNERS,repeat=2)):
        post,a,b = parts[3*i:3*i+3]
        lower = parts[12+2*(i%2)]
        upper = parts[13+2*(i//2)]
        for m in (lower,upper):
            corners(m,[x-.3,x+.3],[10.5],[z-.3,z+.3])
        for loop,t in [(a,-.21),(b,.11)]:
            for m in (post,loop):
                corners(m,[x-.4,x+.4],[9.6,9.7],[z+t,z+t+.1])
            for m in (loop,lower):
                corners(m,[x-.5,x-.4,x+.4,x+.5],[11],[z+t,z+t+.1])


@pytest.mark.parametrize('i,d',list(product(range(16),range(3))))
def test_damage(i,d):
    parts = [m for _,m in frame()]
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        check(parts)


def test_stock():
    parts = list(frame())
    check([m for _,m in parts])
    volumes = dict(trunk=6.4-.016,cane=.1*(1.5-.8*1.3),
                   warp=4.5-.36-.08,weft=4.5-.36)
    for role,m in parts:
        assert m.is_volume and m.body_count==1
        assert m.volume==pytest.approx(volumes[role])
        if role=='cane':
            assert m.euler_number==0


def test_hip_shells():
    for role,m in field():
        assert m.is_volume
        x,y,z = m.vertices.T
        assert np.all(abs(x)<=-z+1e-10)
        if role=='ring' and min(y)==11.3:
            assert min(-z[y==11.3])==pytest.approx(3.85)


def test_village():
    counts = Counter()
    for role,m in builder('sumba_wula')():
        counts[role] += 1
        if role=='cap':
            assert m.bounds[1,1]>21
        m.apply_translation(-m.vertices[0].copy())
    assert counts['trunk']==28 and counts['cane']==56
    assert counts['rib']==2856 and counts['ring']==672
    assert sum(counts[r] for r in ['reed','rush','straw'])==28224
