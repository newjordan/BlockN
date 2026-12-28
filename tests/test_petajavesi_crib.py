from collections import Counter
import numpy as np
import pytest
from core.architecture.petajavesi_crib import truss, crib, turn, T, arm
from core.architecture.timber_monuments import builder


def seated(parts):
    for i,(y,h,a,b) in enumerate([(21,1,9.45,10.55),(22,.6,9.5,10.5)]):
        for m,(lo,hi,u,v) in zip(parts[4*i:4*i+4],[(a,b,-a*T,-.2),(a,b,.2,a*T),
                                                     (a,9.8,-.2,.2),(10.2,b,-.2,.2)]):
            x,Y,z = m.vertices.T
            if not np.allclose([min(x),max(x),min(Y),max(Y)],[lo,hi,y,y+h]):
                return False
            for r in (min(x),max(x)):
                if not np.allclose(sorted(z[x==r]),np.repeat([u*r/a if u<-.2 else u,v*r/a if v>.2 else v],2)):
                    return False
    return np.allclose(parts[-1].bounds,[[9.8,20.7,-.2],[10.2,22.6,.2]])


@pytest.mark.parametrize('part',range(9))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.08)
def test_damage(part,shift):
    parts = [m for _,m in truss()]
    assert seated(parts)
    parts[part].apply_translation(shift)
    assert not seated(parts)


def test_laps():
    assert sum(m.volume for _,m in truss())==pytest.approx(T*(22+12)+.3*.16)
    for j in range(12):
        for (_,a),(_,b) in zip(crib(j),turn(crib(j),1)):
            assert np.isclose(np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2),0).sum()==4
        assert sum(m.volume for _,m in crib(j))==pytest.approx(8*T)


def test_seats():
    pts = [m for role,m in arm() if role in ('post','rib')][1:]
    for post,rib in zip(pts[::2],pts[1::2]):
        for x,y,z in post.vertices:
            if y>1:
                assert y==pytest.approx(min(rib.vertices[:,1])+.8*(10.8-abs(z)))


def test_church():
    counts = Counter(role for role,_ in builder('petajavesi_crib')())
    assert counts['key']==4 and counts['rib']==120
    assert counts['kawara']==8*(80*34+4*9*14)
