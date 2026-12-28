from collections import Counter
import numpy as np
import pytest
from core.architecture.nikko_sanda import grillage
from core.architecture.timber_monuments import builder


def fit(parts,r):
    for i,s in enumerate((-1,1)):
        bed,cross,*pins = parts[i*4:i*4+4]
        for j,t in enumerate((-1,1)):
            pin = pins[j]
            assert np.allclose(pin.bounds,[[t*r-.08,0,s*r-.08],[t*r+.08,.94,s*r+.08]])
            for beam,lo,hi in [(bed,0,.36),(parts[4*j+1],.36,.8)]:
                v = beam.vertices-[t*r,0,s*r]
                corners = v[np.all(np.isclose(abs(v[:,[0,2]]),.08),axis=1)]
                assert len(corners)==8
                assert np.allclose(sorted(corners[:,1]),[lo]*4+[hi]*4)


@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,delta):
    parts = [m for _,m in grillage(5)]
    fit(parts,5)
    parts[index].apply_translation(delta)
    with pytest.raises(AssertionError):
        fit(parts,5)


@pytest.mark.parametrize('level',range(5))
def test_laps(level):
    r = 5-level*.6
    parts = [m for _,m in grillage(r)]
    fit(parts,r)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*((2*r+2)*.6*.8-.6**2*.8+.16**2*.14))


def test_precinct():
    c = Counter(role for role,_ in builder('nikko_sanda')())
    assert c['halo']==18 and c['jewel']==2
    assert c['bed']==c['cross']==20 and c['pin']==40
    assert c['kusabi']>=160 and c['hashira']>=80
    assert c['kawara']>20000
