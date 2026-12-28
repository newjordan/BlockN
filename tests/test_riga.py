from collections import Counter
import numpy as np
import pytest
from core.architecture.riga import hull, scarf
from core.architecture.timber_monuments import builder


def seated(parts):
    left,right,a,b = [m.vertices for m in parts]
    if not np.allclose(left+right,[0,1,0]+np.column_stack((np.zeros((16,2)),2*left[:,2]))):
        return False
    for key,heel,sign in [(a,right,-1),(b,left,1)]:
        face = key[np.isclose(key[:,0],sign*.5)]
        corners = heel[[3,4,11,12]]
        if len(face)!=4 or not np.allclose(corners[:,0],face[:,0]):
            return False
        if not np.allclose(np.sort(face[:,1]),np.sort(corners[:,1])):
            return False
        if not np.allclose(np.sort(face[:,2]),[-.8,-.8,.8,.8]):
            return False
    return np.allclose(a[4:],b[:4])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.05)
def test_damage(part,delta):
    parts = [m for _,m in scarf()]
    assert seated(parts)
    parts[part].apply_translation(delta)
    assert not seated(parts)


def test_drive_path():
    l,r,a,b = [m for _,m in scarf()]
    assert all(m.is_volume for m in (l,r,a,b))
    assert l.volume+r.volume+(a.volume+b.volume)/1.6 == pytest.approx(12)
    for d in np.linspace(0,1.6,65):
        # Left key is widest at +Z, so withdraw that way. Compare mating planes.
        z = np.linspace(-.8+d,.8-d,9)
        if d<=.8:
            assert np.all(np.interp(z-d,a.vertices[4:6,2],a.vertices[4:6,0]) <=
                          np.interp(z+d,b.vertices[:2,2],b.vertices[:2,0]))


def test_rib_beds():
    skin = [m for role,m in hull() if role=='kawara']
    ribs = [m for role,m in hull() if role=='rib']
    for i,rib in enumerate(ribs):
        panel = skin[i//36*216+i%36]
        bed = panel.vertices[[0,1,4,5]]
        top = rib.vertices[[2,3,6,7]]
        assert np.allclose(top[:2],bed[:2])
        assert np.allclose(top[2:],.2*bed[:2]+.8*bed[2:])


def test_exchange():
    c = Counter(role for role,m in builder('riga')())
    assert c['drive']==28 and c['rib']==4032 and c['kawara']==24192
    assert c['king']==c['tie']==56 and c['counter']==84
