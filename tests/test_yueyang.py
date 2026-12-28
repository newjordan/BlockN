from collections import Counter
import numpy as np
import pytest
from core.architecture.yueyang import fan
from core.architecture.timber_monuments import builder


def registered(seat,blade,key):
    # Each corner of the pin must meet the lower bore, the shoulder and upper bore.
    for p in key.vertices:
        for m,y in ((seat,5),(seat,5.24),(blade,5.24),(blade,5.54)):
            if not np.isclose(m.vertices,[p[0],y,p[2]]).all(1).any():
                return False
    return np.allclose(key.bounds[:,1],[5,5.54])


@pytest.mark.parametrize('a',[12,10,8])
@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',np.eye(3))
def test_splayed_bore(a,part,axis):
    for i in range(4*a):
        parts = [m for _,m in fan(a,i)]
        assert registered(*parts)
        assert parts[0].volume==pytest.approx(.64*(.48*.54-.26*.3)-.1*.16*.24)
        assert parts[2].volume==pytest.approx(.1*.16*.54)
        parts[part].apply_translation(.035*axis)
        assert not registered(*parts)


def test_three_skirts():
    c = Counter()
    for role,m in builder('yueyang')():
        c[role]+=1
        if role=="ridge":
            assert m.volume>0
        if role=='saddle':
            assert m.bounds[0,1] in (9,17,25)
    assert c['fan']==c['key']==c['saddle']==480
    assert c['rib']==7680
    assert c['kawara']+c['ridge']==23040
    assert c['gong']==180
