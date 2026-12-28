from collections import Counter
import numpy as np
import pytest
from core.architecture.banjarmasin import splice
from core.architecture.timber_monuments import builder


def seated(parts):
    for s,beam in zip((1,-1),parts[:2]):
        x,y,z = beam.vertices.T
        for key in parts[2:]:
            a,b,c = key.vertices.T
            for p in key.vertices[(s*a>=0)&(abs(c)>.07)]:
                if not np.any(np.all(np.isclose(beam.vertices,p),axis=1)):
                    return False
        if not np.isclose(x*s,2).any():
            return False
    for key in parts[2:]:
        x,y,z = key.vertices.T
        if np.isclose(z,.2*(y-.3)).sum()!=4:
            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in splice()]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_opposed_drive():
    parts = [m for _,m in splice()]
    assert all(m.is_volume for m in parts)
    assert np.isclose(sum(m.volume for m in parts),4*.6*.8)
    for d in np.linspace(0,.6,61):
        for s,key in zip((-1,1),parts[2:]):
            x,y,z = key.vertices.T
            assert np.isclose(min(s*(z-.2*(y-s*d-.3))),.2*d)


def test_displacement():
    # Dead mass only, assumed 400 kg/m³ throughout, level in fresh water.
    c = Counter()
    volume = 0
    for role,m in builder('banjarmasin')():
        c[role]+=1
        volume+=m.volume
        if role=='float':
            pontoon = m
    assert c['lash']==560 and c['tongue']==c['kusabi']==280
    assert c['float']==56 and c['kawara']==21948 and c['mat']==720
    # Integrate the actual polygonal section in horizontal trapezoids.
    x,y,_ = pontoon.vertices.T
    levels = np.unique(y.round(9))
    widths = [np.ptp(x[np.isclose(y,h)]) for h in levels]
    def displaced(line):
        h = np.minimum(levels,line)
        return 56*40*np.trapezoid(np.interp(h,levels,widths),h)
    assert np.isclose(displaced(0),56*pontoon.volume)
    assert displaced(-.26)<.4*volume<displaced(-.22)
