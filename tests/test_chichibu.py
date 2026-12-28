from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chichibu import jack
from core.architecture.timber_monuments import builder


def engaged(parts):
    foot,ram,key,seat,pin,race,beam = parts
    for m,ends in [(foot,(-.54,-.3,.3,.54)),(ram,(-.3,.3)),(key,(-.82,.82))]:
        for corner in product(ends,(.45,.57),(-.1,.1)):
            if not np.any(np.all(np.isclose(m.vertices,corner),axis=1)):
                return False
    for m in (seat,pin,race,beam):
        if not np.allclose(m.bounds.mean(0)[[0,2]],0):
            return False
    for lower,upper in [(ram,seat),(seat,pin),(seat,race),(race,beam),(pin,beam)]:
        if not np.isclose(lower.bounds[1,1],upper.bounds[0,1]):
            return False
    return True


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in jack(.67)]
    assert engaged(parts)
    parts[i].apply_translation(.015*d)
    assert not engaged(parts)


def test_lift():
    for lift in np.linspace(0,.24,25):
        foot,ram,seat,*_ = [m for _,m in jack(0,lift,False)]
        assert foot.volume==pytest.approx(1.08**2*.92-.6**2*.8-.48*.12*.2)
        assert ram.volume==pytest.approx(.6**2*.84-2*.6*.12*.2)
        assert ram.bounds[:,1]==pytest.approx([.12+lift,.96+lift])
        assert seat.bounds[0,1]==pytest.approx(.96+lift)
        if 0<lift<.24:
            with pytest.raises(ValueError):
                list(jack(0,lift))
    assert engaged([m for _,m in jack(0,0)])
    with pytest.raises(ValueError):
        list(jack(.01,0))


def test_turn():
    for a in np.linspace(0,np.pi/2,73):
        parts = [m for _,m in jack(a)]
        assert engaged(parts)
        pin,race = parts[4:6]
        radius = np.linalg.norm(pin.vertices[:,[0,2]],axis=1).max()
        bore = np.linalg.norm(race.vertices[:,[0,2]],axis=1).min()
        assert bore*np.cos(np.pi/48)-radius>.003


def test_procession():
    counts = Counter()
    gaps = Counter()
    for role,m in builder('chichibu')():
        counts[role]+=1
        if role=='wheel':
            gaps[round(m.bounds[0,1],5)]+=1
    assert gaps=={0:8,.24:16}
    assert counts['amber']+counts['flame']==1320
    assert counts['race']==counts['cotter']==6
    assert counts['kawara']==14688 and counts['spire']==2
