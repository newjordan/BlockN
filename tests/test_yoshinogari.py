from collections import Counter
import numpy as np
import pytest
from core.architecture.yoshinogari import head, ladder
from core.architecture.timber_monuments import builder


def fitted(parts):
    landing,tenon,key = [m.vertices for m in parts]
    def same(a,b):
        return np.allclose(a,b,rtol=0,atol=1e-9)
    sockets = landing[[4,5,6,7,12,13,14,15]]
    if not same(sockets.min(0),tenon.min(0)) or not same(sockets.max(0)[[0,2]],tenon.max(0)[[0,2]]):
        return False
    if not same(sockets[:,1].max(),key[:,1].min()):
        return False
    for x,y,z in tenon[[4,5,6,7,12,13,14,15]]:
        edge = key[np.isclose(key[:,0],x)]
        if len(edge)!=4 or not edge[:,2].min()<z<edge[:,2].max():
            return False
        if not same(y,edge[:,1].min()) and not same(y,(edge[:,1]+.1*edge[:,2]).max()-.1*z):
            return False
    return True


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('d',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(i,d):
    parts = [m for _,m in head()]
    assert fitted(parts)
    parts[i].apply_translation(.02*d)
    assert not fitted(parts)


@pytest.mark.parametrize('h',[3,9])
def test_withdrawal(h):
    parts = list(ladder(h))
    for j in (0,4):
        landing,tenon,key,stile = [m for _,m in parts[j:j+4]]
        assert all(m.is_volume for m in (landing,tenon,key,stile))
        assert stile.bounds[1,1]==landing.bounds[0,1]==tenon.bounds[0,1]
        assert landing.volume==pytest.approx((2.6*.7-.26**2)*.4)
        assert tenon.volume==pytest.approx(.26**2*.7-.19*.26*(.14-.1*.25))
        # Compare the two linear roofs at both ends of their moving overlap.
        for pull in np.linspace(0,.46,47):
            v = key.vertices-[0,h,-4+pull]
            for z in (.12,min(.38,v[:,2].max())):
                if z>=.12:
                    assert (v[:,1]+.1*v[:,2]).max()-.1*z==pytest.approx(.54-.1*z-.1*pull)


def test_enclosure():
    c = Counter(k for k,m in builder('yoshinogari')())
    assert c['stake']==c['tip']==1056
    assert c['tenon']==c['landing']==c['kusabi']==c['split']==34
    assert c['tread']==270 and c['guard']==72 and c['brace']==60
    assert c['rafter']==714 and c['reed']+c['honey']+c['straw']==29920
    assert sum(c.values())==36127
