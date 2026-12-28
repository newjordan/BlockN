from collections import Counter
import numpy as np
import pytest
from core.architecture.maramures_hay import lock, SEATS
from core.architecture.timber_monuments import builder


def check(parts,h):
    mast,sleeve,bolt,key = parts
    assert np.allclose(mast.bounds,[[-.35,0,-.35],[.35,11,.35]])
    assert np.allclose(sleeve.centroid,[0,h,0])
    assert np.allclose(bolt.bounds,[[-.21,h-.21,-.8],[.21,h+.21,.94]])
    assert np.allclose(key.bounds,[[-.06,h-.32,.65],[.06,h+.32,.77]])
    for m,n in ((mast,8),(sleeve,16)):
        x,y,z = m.vertices.T
        assert np.sum(np.isclose(abs(x),.12)&np.isclose(abs(y-h),.12))==n


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(i,delta):
    parts = [m for _,m in lock(7)]
    check(parts,7)
    parts[i].apply_translation(delta)
    with pytest.raises(AssertionError):
        check(parts,7)


@pytest.mark.parametrize('h',SEATS)
def test_seats(h):
    parts = [m for _,m in lock(h)]
    check(parts,h)
    assert all(m.is_volume for m in parts)
    assert [m.volume for m in parts]==pytest.approx([
        .7**2*11-6*.24**2*.7,1.3**2-.72**2-.24**2*.58,
        .42**2*.15+.24**2*1.59-.12**2*.24,.12**2*.64])


def test_fair():
    c = Counter(r for r,_ in builder('maramures_hay')())
    assert c['sleeve']==c['mast']==c['keeper']==c['bolt']==28
    assert c['hashira']==70 and c['kusabi']==140
    assert c['rafter']==896 and c['spire']==7
    assert c['slate']+c['ash']>48000
