from collections import Counter
import numpy as np
import pytest
from core.architecture.rotorua import cradle, waka
from core.architecture.timber_monuments import builder


def registered(parts):
    bed,left,right,*ties = [m.vertices for m in parts]
    for rope in ties:
        for x in (-.45,-.35,.35,.45):
            for z in np.unique(rope[:,2]):
                for wood,h in [(bed,1),(bed,1.6),(left if x<0 else right,1.6),
                               (left if x<0 else right,2.2)]:
                    if not np.isclose(wood,[x,h,z]).all(1).any():
                        return False
                for h in (1,2.2):
                    if not np.isclose(rope,[x,h,z]).all(1).any():
                        return False
    return True


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('shift',np.vstack((np.eye(3),-np.eye(3)))*.04)
def test_damage(index,shift):
    parts = [m for _,m in cradle()]
    assert registered(parts)
    parts[index].apply_translation(shift)
    assert not registered(parts)


def test_binding_fill():
    bed,left,right,a,b = [m for _,m in cradle()]
    assert bed.volume == pytest.approx(4*.6*.8-4*.1*.1*.6)
    assert left.volume == pytest.approx(right.volume)
    # Full stock plus two bottom returns beneath the sleeper.
    assert sum(m.volume for m in (bed,left,right,a,b)) == pytest.approx(4*.6*.8+1.2*.7*2+2*.9*.1*.1)


def test_hull():
    soles = [m.vertices for r,m in waka() if r=='sole']
    for a,b in zip(soles,soles[1:]):
        assert np.allclose(a[1::2],b[::2])
    assert min(m[:,1].min() for m in soles)==2.3


def test_courts():
    c = Counter(r for r,m in builder('rotorua')())
    assert c['sleeper']==51 and c['flax']==102 and c['sole']==126
    assert c['rush']+c['reed']==16896
