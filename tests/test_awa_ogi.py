from collections import Counter
import numpy as np
import pytest
from core.architecture.awa_ogi import screen
from core.architecture.timber_monuments import builder


def seated(parts):
    axis = parts[0].bounds.mean(0)
    for i,m in enumerate(parts[1:]):
        v = m.vertices-axis
        bore = np.isclose(np.linalg.norm(v[:,:2],axis=1),.105)
        if bore.sum()!=64 or not np.isclose(v[:,2].mean(),[-.62,.62,*np.arange(-6,7)*.08][i]):
            return False
    return True


def hinge(step):
    return [m for r,m in screen(step) if r not in ('boss','silk')]


@pytest.mark.parametrize('i',range(16))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.02)
def test_damage(i,delta):
    parts = hinge(.19)
    assert seated(parts)
    parts[i].apply_translation(delta)
    assert not seated(parts)


def test_motion():
    for step in np.linspace(0,.19,33):
        assert seated(hinge(step))
        tips,ends = [],[]
        for r,m in screen(step):
            assert m.is_volume
            if r=='silk':
                ends.append(m.vertices[np.bincount(m.faces.flatten())==24])
            if r in ('red','indigo','sun'):
                tips.append(m.vertices[np.linalg.norm(m.vertices[:,:2],axis=1)>2].mean(0))
        a,b = np.array(ends).transpose(1,0,2)
        assert np.allclose(np.linalg.norm(a-b,axis=1),.31)
        assert np.allclose(a[::2],tips[:-1]) and np.allclose(b[1::2],tips[1:])
        assert np.allclose(b[::2],a[1::2])
    with pytest.raises(ValueError):
        list(screen(.2))


def test_palace():
    c = Counter(r for r,m in builder('awa_ogi')())
    assert c['pivot']==18 and c['silk']==432 and c['bench']==648
    assert c['ridge']==6 and c['kawara']==16968 and c['kusabi']==312


def test_suspension():
    from core.architecture.awa_ogi import gallery
    stock = [(r,m.bounds) for r,m in gallery(16)]
    for role,h in stock:
        if role=='hanger':
            for name,i in [('rail',0),('nuki',1)]:
                assert any(np.isclose(b[1-i,1],h[i,1]) and
                           np.all(np.minimum(b[1,::2],h[1,::2])>np.maximum(b[0,::2],h[0,::2]))
                           for r,b in stock if r==name)
