from collections import Counter
import numpy as np
import pytest
from core.architecture.nara_yumi import bent, crown, gallery
from core.architecture.timber_monuments import builder


def seated(parts):
    fork,tongue,pin = [m.vertices for m in parts]
    for m,wall,plane in [(fork,.16,.5),(tongue,-.16,.2)]:
        if not np.allclose([m[abs(m[:,0])<.5,2].min(),m[abs(m[:,0])<.5,2].max()],[-plane,plane]):
            return False
        x,y,z = m.T
        face = np.isclose(x,wall if wall>0 else wall+.12*z)
        face &= (y>10.1)&(y<10.9)
        if face.sum() != (8 if wall>0 else 4) or not np.allclose(np.unique(y[face]),[10.32,10.68]):
            return False
    x,y,z = pin.T
    return (np.allclose(x[:4],-.16+.12*z[:4]) and np.allclose(x[4:],.16)
            and np.allclose(np.unique(y),[10.32,10.68]) and np.allclose(np.unique(z),[-.8,.8]))


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('shift',np.vstack((np.eye(3),-np.eye(3)))*.06)
def test_damage(index,shift):
    parts = [m for _,m in crown()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_draw():
    fork,tongue,pin = [m.vertices for _,m in crown()]
    for d in np.linspace(.25,0,51):
        for z in np.linspace(-.5,.5,101):
            left = np.interp(z+d,pin[:2,2],pin[:2,0])
            if abs(z)<=.2:
                wall = tongue[(tongue[:,0]>-.3)&(tongue[:,0]<0)]
                assert left == pytest.approx(np.interp(z,[-.2,.2],[wall[:,0].min(),wall[:,0].max()])+.12*d)
                assert pin[4,0] < .2+.12*d
            else:
                assert left > -.24
                assert pin[4,0] in fork[:,0]


def test_bearings():
    ribs = [m.vertices for role,m in bent() if role=='bow']
    for group in (ribs[:6],ribs[6:]):
        for a,b in zip(group,group[1:]):
            assert np.allclose(a[:4],b[4:]) or np.allclose(a[4:],b[:4])
    beds = set()
    tops = set()
    for role,m in gallery():
        if role=='taruki':
            beds.add(m.vertices[[0,1,4,5]].round(7).tobytes())
        if role=='stool':
            tops.add(m.vertices[[2,3,6,7]].round(7).tobytes())
    assert len(tops)==225 and tops<=beds


def test_court():
    c = Counter(role for role,m in builder('nara_yumi')())
    assert c['bow']==600 and c['draw']==50 and c['stand']==48
    assert c['kawara']>16000 and c['stool']==450
