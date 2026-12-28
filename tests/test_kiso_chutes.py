from collections import Counter
from math import pi, sin
import numpy as np
import pytest
from core.architecture.kiso_chutes import brake
from core.architecture.timber_monuments import builder


def fitted(parts):
    jaw,journal,cam,shaft,key,lever = parts
    if not np.allclose(jaw.bounds,[[-.5,-.36,-.5],[.5,0,.5]]):
        return False
    for m,y,h in [(journal,-.36,.36),(cam,0,1.2)]:
        for corner in ([.12,y,-.12],[-.12,y+h,.12]):
            if not np.any(np.all(np.isclose(m.vertices,corner),axis=1)):
                return False
    for peg in (key,lever):
        for x in (-.12,.12):
            for _,y,z in peg.vertices:
                if not np.any(np.all(np.isclose(shaft.vertices,[x,y,z]),axis=1)):
                    return False
        if not np.isclose(peg.centroid[0],0):
            return False
    return True


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(i,delta):
    parts = [m.apply_translation([1.52,0,0]) for _,m in brake(0)][:6]
    assert fitted(parts)
    parts[i].apply_translation(delta)
    assert not fitted(parts)


def test_drive():
    jaw,journal,cam,shaft,key,lever = [m for _,m in brake(0)][:6]
    assert shaft.volume==pytest.approx(.24**2*1.92-.24*.1*.22)
    for m,r,h,n in [(journal,.25,.36,48),(cam,.72,1.2,192)]:
        assert m.euler_number==0
        assert m.volume==pytest.approx(h*(n/2*r*r*sin(2*pi/n)-.24**2))
    assert np.sqrt(.45**2+.05**2)<.46  # cotter clears lips


def test_release():
    gaps = []
    for angle in np.linspace(0,pi,97):
        left,right = [m for r,m in brake(angle) if r=='cam']
        gaps.append(right.bounds[0,0]-left.bounds[1,0])
        assert gaps[-1]==pytest.approx(1.6-.4*np.cos(angle))
        assert left.bounds[1,0]==pytest.approx(-right.bounds[0,0])
    assert np.diff(gaps).min()>0
    assert [gaps[0],gaps[-1]]==pytest.approx([1.2,2])
    with pytest.raises(ValueError):
        list(brake(pi+.01))


def test_exchange():
    c = Counter(r for r,_ in builder('kiso_chutes')())
    assert c['cam']==84 and c['hinoki']==42 and c['pile']==300
    assert c['kusabi']==208 and c['kawara']==20480
