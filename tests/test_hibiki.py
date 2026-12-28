from collections import Counter
import numpy as np
import pytest
from core.architecture import hibiki
from core.architecture.timber_monuments import builder


def seated(stock):
    left,right,peg,a,b,eye,arm,shoe = stock
    axis = peg.bounds.mean(0)[:2]
    stack = [a,left,eye,right,b]
    for m in stack:
        radii = np.linalg.norm(m.vertices[:,:2]-axis,axis=1)
        if m.euler_number or not np.isclose(radii,.15).sum()==64:
            return False
    levels = np.array([m.bounds[:,2] for m in stack])
    if not np.allclose(levels, np.array([[-.45,-.35],[-.35,-.15],[-.15,.15],[.15,.35],[.35,.45]])+peg.centroid[2]):
        return False
    # The drop arm terminates flush with the two rotating shoulders.
    origin = eye.bounds.mean(0)
    delta = shoe.bounds.mean(0)-origin
    return (np.isclose(np.linalg.norm(delta),12) and
            np.allclose(arm.bounds.mean(0),origin+delta*6.05/12) and
            np.allclose(np.sort((arm.vertices-origin)@delta/12),[.36]*4+[11.74]*4))


@pytest.mark.parametrize('i',range(8))
def test_damage(i):
    stock = [m for _,m in hibiki.fork(1)]
    assert seated(stock)
    stock[i].apply_translation([.05,.05,.05])
    assert not seated(stock)


@pytest.mark.parametrize('travel',np.linspace(-2,2,9))
def test_swing(travel):
    assert seated([m for _,m in hibiki.fork(travel)])
    stock = list(hibiki.cradle(travel))
    log = stock[0][1]
    shoes = [m.bounds.mean(0) for r,m in stock if r=='shoe']
    assert np.allclose([p[1] for p in shoes],log.centroid[1])
    assert np.allclose([p[0] for p in shoes],np.repeat([8,16],2)-travel)
    assert np.isclose(log.bounds[0,0]-4,2-travel)
    if travel==2:
        assert abs(log.centroid[1]-8.16)<.01


def test_gallery():
    c = Counter(role for role,_ in builder('hibiki')())
    assert c['shumoku']==2 and c['rocker']==8 and c['cheek']==16
    assert c['hanger']==34 and c['web']==128 and c['girt']==96
    assert c.total()>30000
