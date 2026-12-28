from collections import Counter
import numpy as np
import pytest
from core.architecture.ujicha import pivot
from core.architecture.timber_monuments import builder


def fits(parts):
    post,journal,disc,band,head,key,washer = parts
    hole = head.vertices[[4,5,6,7,12,13,14,15]]
    def same(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    return (same(post.bounds.mean(0)+[0,.46,0],journal.bounds.mean(0)) and
            same(disc.bounds.mean(0)+[0,.005,0],journal.bounds.mean(0)) and
            same(band.bounds.mean(0),disc.bounds.mean(0)+[0,.14,0]) and
            same(head.bounds.mean(0),journal.bounds.mean(0)+[0,.26,0]) and
            same([hole.min(0),hole.max(0)],key.bounds+[[0,0,.24],[0,0,-.24]]) and
            same(washer.bounds.mean(0),key.bounds.mean(0)-[0,.08,0]))


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in pivot()]
    assert fits(parts)
    parts[i].apply_translation(.015*d)
    assert not fits(parts)


def test_rotation():
    post,journal,disc,band,head,key,washer = [m for _,m in pivot()]
    assert head.volume==pytest.approx(.16*(.16*.32-.08**2))
    assert washer.bounds[1,1]==pytest.approx(key.bounds[0,1])
    assert np.linalg.norm(head.vertices[:,[0,2]],axis=1).max()<.121*np.cos(np.pi/32)
    assert disc.bounds[1,1]<washer.bounds[0,1]
    assert post.bounds[1,1]==pytest.approx(disc.bounds[0,1])
    for angle in np.linspace(0,2*np.pi,65):
        points = journal.vertices[:,[0,2]]
        normals = angle+np.arange(32)*np.pi/16
        assert (points@np.array([np.cos(normals),np.sin(normals)])).max()<.124*np.cos(np.pi/32)


def test_estate():
    c = Counter(r for r,m in builder('ujicha')())
    assert c['disc']==c['cotter']==96 and c['leaf']==c['tray']==576
    assert c['kawara']==17632 and c['post']==156 and c['tread']==144
