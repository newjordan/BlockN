from collections import Counter
import numpy as np
import pytest
from core.architecture import woolhall as w
from core.architecture.timber_monuments import builder


def registered(parts):
    tie,post,peg = parts
    for stock,depth in [(tie,.35),(post,.14),(peg,.54)]:
        for x in (-.06,.06):
            for y in (10.29,10.41):
                for z in (-depth,depth):
                    if not np.any(np.all(np.isclose(stock.vertices,[x,y,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',np.eye(3))
def test_trenail_damage(part,axis):
    parts = [m for _,m in w.crown()]
    assert all(m.is_volume for m in parts) and registered(parts)
    parts[part].apply_translation(.08*axis)
    assert not registered(parts)


def test_exchange():
    c = Counter()
    for role,m in builder('woolhall')():
        c[role]+=1
        if role=='tie':
            assert m.volume==pytest.approx(20*.7*.7-.4*.28*.7-.12**2*.42)
        if role=='crown':
            assert m.volume==pytest.approx(.64**2*4.9+.4*.28*.84-.12**2*.28)
    assert c['tie']==c['peg']==c['crown']==c['jetty']==15
    assert c['pad']==60 and c['glass']==280 and c['cloth']==98
    assert c['spar']==360 and c['clay']+c['rust']==11880
