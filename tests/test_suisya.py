from math import pi
import numpy as np
import pytest
from core.architecture.suisya import wheel, gears, sash, shed, block


def stock(parts):
    p = {}
    for r,m in parts:
        p.setdefault(r,[]).append(m)
    return p


def test_wheel_support():
    p = stock(wheel(.3))
    axle = p['axle'][0].bounds
    def borne(piers):
        return all(any(m.bounds[0,2]<z<m.bounds[1,2] and
                       np.isclose(m.bounds[1,1],axle[0,1]) for m in piers)
                   for z in (-12.4,-9,-5.7))
    assert borne(p['pier']) and not borne(p['pier'][1:])
    assert len(p['bucket'])==len(p['sole'])==40


def test_cog_pitch():
    for angle in (0,.034,.067,.4):
        teeth = stock(gears(angle))['cog']
        def uniform(group,x,n):
            centers = np.array([m.vertices.mean(0) for m in group])
            t = np.sort(np.arctan2(centers[:,1]-4.5,centers[:,0]-x))
            return np.allclose(np.diff(np.r_[t,t[0]+2*pi]),2*pi/n)
        assert uniform(teeth[:48],0,48) and uniform(teeth[48:],3,24)
        assert not uniform(teeth[49:],3,24)


def test_stroke_and_pit():
    boards = stock(shed())['board']
    heights = []
    for t in np.linspace(0,2*pi,17):
        p = stock(sash((pi/24-t)/2))
        a,b = [m.bounds.mean(0) for m in p['pin']]
        assert np.linalg.norm((a-b)[:2])==pytest.approx(3.2)
        heights.append(b[1])
        def clear(fixed):
            return not any((np.minimum(m.bounds[1],f.bounds[1])-
                            np.maximum(m.bounds[0],f.bounds[0])>1e-8).all()
                           for m in p['stile']+p['blade']+p['yoke'] for f in fixed)
        assert clear(boards+p['guide'])
        assert not clear([block(1,5,8.8,9,-3.5,-2.5)])
    assert np.ptp(heights)==pytest.approx(.96)
