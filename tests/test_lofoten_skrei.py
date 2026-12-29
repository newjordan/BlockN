from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.lofoten_skrei import springer, crossing, bent
from core.architecture.timber_monuments import builder


def contact(mesh, point):
    assert np.linalg.norm(mesh.vertices-point,axis=1).min()<1e-8


def fit(parts):
    pier,fork,draw,lock,over,under = parts
    for x,y,z in product((-.42,-.14,.14,.42),(4.2,5.5),(-.2,.2)):
        for m in (pier,fork):
            contact(m,[x,y,z])
    for x,z in product((-.75,.75),(-.1,.1)):
        for m in (draw,lock):
            contact(m,[x,4.8+.16*x/1.5,z])
        contact(draw,[x,4.66,z])
        contact(lock,[x,4.94,z])
    for x,z in [(1,0),(-1,0),(0,.2),(0,-.2)]:
        for m in (over,under):
            contact(m,[x,18.5,z])


@pytest.mark.parametrize('idx,axis',list(product(range(6),range(3))))
def test_damage(idx,axis):
    parts = [m for _,m in (*springer(),*crossing())]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_volume_and_continuity():
    parts = [m for _,m in (*springer(),*crossing())]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(1.1*5*.96+.4*.28*.2)
    assert sum(m.volume for m in parts[4:])==pytest.approx(2*4*.4-.4)


def test_all_four_heel_seats_and_ridge_seams():
    stock = list(bent())
    for side,s in product((-1,1),repeat=2):
        x = side*12
        z = s*x/5
        fork, = [m for r,m in stock if r=='fork' and np.allclose(m.bounds.mean(0)[[0,2]],[x,z])]
        feet = np.vstack([m.vertices[m.vertices[:,1]==6] for r,m in stock if r=='rib'])
        seat = feet[np.abs(feet[:,0]-x)<.55]
        seat = seat[np.abs(seat[:,2]-z)<.48]
        assert len(seat)==4 and fork.bounds[1,1]==6
        assert np.ptp(seat[:,0])==.5
        for y,d in product((18,19),(-.2,.2)):
            p = [2*side,y,.4*side*s+d]
            assert sum(np.linalg.norm(m.vertices-p,axis=1).min()<1e-8 for _,m in stock)==2


def test_hall():
    counts = Counter(r for r,m in builder('lofoten_skrei')())
    assert counts['fork']==counts['draw']==counts['lock']==52
    assert counts['over']==counts['under']==13 and counts['rib']==1040
    assert sum(counts[r] for r in ('tar','iron','slate'))==21600
