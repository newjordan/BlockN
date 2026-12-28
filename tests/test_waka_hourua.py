from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.waka_hourua import crossing,skin
from core.architecture.timber_monuments import builder


def locked(parts):
    wale,boom,*wraps = [set(map(tuple,m.vertices.round(6))) for m in parts]
    for s,t in product((-1,1),repeat=2):
        if (s*.32,0,t*.32) not in wale & boom:
            return False
        for r,w in zip((.32,.42,.52),wraps):
            if not {(s*r,y,t*r) for y in (-.5,.5)} <= w:
                return False
    return len(wraps)==3


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('delta',.02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    parts = [m for _,m in crossing()]
    assert locked(parts)
    parts[part].apply_translation(delta)
    assert not locked(parts)


def test_return_paths():
    a,b,*wraps = [m for _,m in crossing()]
    assert a.is_volume and b.is_volume
    assert a.volume+b.volume==pytest.approx(8*.64*.66-.64**2*.32)
    for r,m in zip((.32,.42,.52),wraps):
        assert m.is_volume and m.body_count==1 and m.euler_number==0
        assert m.volume==pytest.approx(4*.08**2+4*.06*.08*(2*r+.16))


def test_keel_seams():
    for j in range(-95,96):
        z = j/2
        left,right = [skin(-.05,0,a,a+.5,.42,.16) for a in (z-.5,z)]
        assert len(set(map(tuple,left.vertices)) & set(map(tuple,right.vertices)))==4


def test_forum():
    c = Counter(r for r,m in builder('waka_hourua')())
    assert (c['flax'],c['boom'],c['post'],c['thatch'])==(690,230,460,69120)
