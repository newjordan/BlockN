from collections import Counter
import numpy as np
import pytest
from core.architecture.pilatus import slide
from core.architecture.timber_monuments import builder


def seated(parts):
    rail,jaw,*blocks = parts
    for m,ends in ((rail,(-2.85,1.5)),(jaw,(-1.2,1.2))):
        for x in ends:
            for y,w in ((.18,.12),(.34,.12),(.34,.28),(.6,.28)):
                for z in (-w,w):
                    if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                        return False
    for m,(a,b) in zip(blocks,[(-2.85,-2.55),(1.2,1.5),(-2.55,-2.1),(-2.1,-1.65),(-1.65,-1.2)],strict=True):
        h,w = (.98,.28) if b-a<.4 else (.78,.26)
        if not np.allclose(m.bounds,[[a,.6,-w],[b,h,w]]):
            return False
    return True


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(i,delta):
    parts = [m for _,m in slide()]
    assert seated(parts)
    parts[i].apply_translation(delta)
    assert not seated(parts)


def test_staged_stroke():
    rail,jaw,low,high,*packs = [m for _,m in slide()]
    assert rail.is_volume and jaw.is_volume
    assert rail.volume/4.35==pytest.approx(.34*.24+.26*.56)
    assert jaw.volume/2.4+rail.volume/4.35==pytest.approx(.6*.84+.18*.24)
    for stage in range(3):
        packs.pop()
        stop = (packs[-1] if packs else low).bounds[1,0]
        for travel in np.linspace(stage*.45,(stage+1)*.45,46):
            a,b = jaw.bounds[:,0]-travel
            assert stop-1e-8<=a<b<=high.bounds[0,0]
            assert rail.bounds[0,0]<=a and b<=rail.bounds[1,0]
        assert a==pytest.approx(stop)
    assert travel==pytest.approx(1.35)


def test_gallery():
    c = Counter(r for r,_ in builder('pilatus')())
    assert c['jaw']==c['spine']==c['prop']==160 and c['pack']==480
    assert c['larch']+c['stripe']==2000 and c['kusabi']==100
    assert c['rafter']==97 and c['sleeper']==147
