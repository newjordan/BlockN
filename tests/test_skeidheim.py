from collections import Counter
import numpy as np
import pytest
from core.architecture import skeidheim
from core.architecture.timber_monuments import builder


def seated(parts):
    fore,aft,key = parts
    for stock,y,b in ((fore,.74,.23),(aft,.95,.23),(key,.74,.43),(key,.95,.43)):
        for x in (-b,b):
            for z in (-.15,.15):
                if not np.any(np.all(np.isclose(stock.vertices,[x,y,z]),axis=1)):
                    return False
    return True


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('part',range(3))
def test_keel_damage(axis,part):
    parts = [m for _,m in skeidheim.keel()]
    assert all(m.is_volume for m in parts) and seated(parts)
    assert sum(m.volume for m in parts)==pytest.approx(40*.46*.6+.4*.21*.3)
    parts[part].apply_translation(.08*axis)
    assert not seated(parts)


@pytest.mark.parametrize('side',[-1,1])
def test_ship_knees(side):
    chain = [skeidheim.knee(side,0,k) for k in range(12)]
    assert all(m.is_volume for m in chain)
    for a,b in zip(chain,chain[1:]):
        assert len(set(map(tuple,a.vertices)) & set(map(tuple,b.vertices)))==4
    assert max(chain[0].vertices[:,0]*side)==11
    assert max(chain[-1].vertices[:,1])==8


def test_winter_hall():
    c = Counter(role for role,_ in builder('skeidheim')())
    assert c['fore']==c['aft']==c['lock']==2
    assert c['pine']+c['tar']+c['wale']==2*2*12*44
    assert c['pad']==c['mast']==30 and c['knee']==360
    assert c['shake']+c['split']==15600 and c['tie']==15
