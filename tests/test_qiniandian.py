from collections import Counter
from math import tau, cos, sin
import numpy as np
import pytest
from core.architecture import qiniandian as q
from core.architecture.timber_monuments import builder


def fitted(parts, r, h, angle):
    c,s = cos(angle),sin(angle)
    head,tail,*steps = [m.vertices @ np.array([[c,0,-s],[0,1,0],[s,0,c]])
                        - [r,h,0] for m in parts]
    # Four longitudinal arrises must coincide across both faces of the head.
    for y,w in [(.32,.32),(.72,.2)]:
        for z in (-w,w):
            for stock,ends in [(head,[-.5,.5]),(tail,[-2.25,2.75])]:
                edge = stock[np.isclose(stock[:,1],y)&np.isclose(stock[:,2],z),0]
                if len(edge)!=2 or not np.allclose(sorted(edge),ends):
                    return False
    for j,m in enumerate(steps):
        w = .54+.39*j
        if not np.allclose([m.min(0),m.max(0)],
                           [[-.5,-.9+j*.3,-w],[.5,-.6+j*.3,w]]):
            return False
    return True


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('piece',range(5))
def test_displaced_capital(piece,axis):
    for r,h,n in q.RINGS:
        for k in range(n):
            angle = tau*k/n
            parts = [m for _,m in q.turn(q.capital(r,h),angle)]
            assert fitted(parts,r,h,angle)
            parts[piece].apply_translation(.06*axis)
            assert not fitted(parts,r,h,angle)


def test_rotunda():
    counts = Counter()
    columns = Counter()
    for role,m in builder('qiniandian')():
        counts[role] += 1
        if role=='column':
            columns[round(np.linalg.norm(m.vertices.mean(0)[[0,2]]))] += 1
    assert columns=={5:4,10:12,15:12}
    assert counts['tail']==counts['head']==28 and counts['dou']==84+5*48  # includes five caisson courses
    assert counts['blue']==counts['roll']==9216 and counts['rafter']==2304
