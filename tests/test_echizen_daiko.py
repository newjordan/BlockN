from collections import Counter
import numpy as np
import pytest
from core.architecture.echizen_daiko import drive, beater, drum
from core.architecture.timber_monuments import builder


def seated(parts):
    shaft,lever,key = [m.vertices for m in parts]
    for wood,depth in [(shaft,.2),(lever,.4)]:
        for s in (-1,1):
            for t in (-1,1):
                lip = key[np.isclose(key[:,1],t*.08)&(key[:,0]*s>0)]
                if len(lip)!=2:
                    return False
                for z in (-depth,depth):
                    a,b = lip
                    corner = a+(b-a)*(z-a[2])/(b[2]-a[2])
                    if not np.isclose(wood,corner).all(1).any():
                        return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.03)
def test_damage(index,delta):
    parts = [m for _,m in drive()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_stock():
    shaft,lever,key = [m for _,m in drive()]
    assert shaft.volume == pytest.approx(4*.4**2-.2*.16*.4)
    assert lever.volume == pytest.approx(.72*(3.05*.8-.4**2)-.2*.16*.4)
    assert key.volume == pytest.approx(.2*.16*1.2*(1+.35*.05))
    key.apply_transform(np.diag([-1,1,-1,1]))
    assert not seated([shaft,lever,key])


def test_stroke():
    face = min(m.bounds[0,2] for r,m in drum() if r=='hide')
    gaps = []
    for angle in np.linspace(0,.8,65):
        parts = dict(beater(angle))
        gaps.append(face-parts['mallet'].bounds[1,2])
        for role,radius in [('bearing',.325),('journal',.32)]:
            radii = np.linalg.norm(parts[role].vertices[:,1:]-[7,-1.65],axis=1)
            assert (min(radii) if role=='bearing' else max(radii)) == pytest.approx(radius)
    assert gaps[0]==pytest.approx(0) and min(np.diff(gaps))>0
    with pytest.raises(ValueError):
        list(beater(-.02))


def test_palace():
    c = Counter(r for r,m in builder('echizen_daiko')())
    assert c['barrel']==c['cotter']==9 and c['sling']==18
    assert c['ridge']==3 and c['deck']==8 and c['kawara']>15000


def test_shoes():
    count = 0
    for role,m in builder('echizen_daiko')():
        if role=='fascia':
            soffit = m.vertices.reshape(2,2,2,3)[:,0]
        if role=='shoe':
            assert np.allclose(m.vertices.reshape(2,2,2,3)[:,1],soffit)
            assert np.ptp(m.vertices.reshape(2,2,2,3)[:,0,:,1])<1e-9
            count += 1
    assert count>900
