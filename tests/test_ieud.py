from collections import Counter
import numpy as np
import pytest
from core.architecture.ieud import peal
from core.architecture.timber_monuments import builder


def seated(parts):
    stock = parts[0]
    for i in (1,7):
        bush,left,right,bed,cap,stool = parts[i:i+6]
        a,b = bush.bounds[:,0]
        if not np.allclose([left.bounds[1,0],right.bounds[0,0],a+.01,b-.01],
                           [a,b,*bed.bounds[:,0]]):
            return False
        if not (np.allclose(bed.bounds[1,1],cap.bounds[0,1]) and
                np.allclose(bed.bounds[:,[0,2]],cap.bounds[:,[0,2]]) and
                np.allclose(bed.bounds[:,[0,2]],stool.bounds[:,[0,2]]) and
                np.isclose(stool.bounds[1,1],bed.bounds[0,1])):
            return False
        for m in (left,right,bush,bed,cap):
            if not np.allclose(m.bounds.mean(0)[2],stock.bounds.mean(0)[2]):
                return False
            if m is not bed and m is not cap and not np.isclose(m.bounds.mean(0)[1],bed.bounds[1,1]):
                return False
        if not np.isclose(stock.bounds.mean(0)[1],bed.bounds[1,1]):
            return False
    return np.isclose(stock.bounds.mean(0)[0],parts[13].bounds.mean(0)[0])


@pytest.mark.parametrize('i',range(13))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(i,shift):
    parts = [m for _,m in peal(.31)]
    assert seated(parts)
    parts[i].apply_translation(shift)
    assert not seated(parts)


def test_swing():
    for angle in np.linspace(-np.pi/4,np.pi/4,65):
        parts = [m for _,m in peal(angle)]
        assert seated(parts)
        assert all(m.bounds[0,1]>-4 and abs(m.vertices[:,2]).max()<2.88 for m in parts[13:])
        # Minimum bore apothem exceeds the rotating journal's circumradius.
        for i in (1,7):
            bush,_,_,bed,cap = parts[i:i+5]
            radius = np.linalg.norm(bush.vertices[:,1:],axis=1).max()
            bore = min(np.linalg.norm(m.vertices[:,1:],axis=1).min() for m in (bed,cap))
            assert bore*np.cos(np.pi/48)-radius>.004
            assert bed.volume+cap.volume == pytest.approx(.6*(1.04**2-24*bore**2*np.sin(np.pi/24)))
    with pytest.raises(ValueError):
        list(peal(.8))


def test_walk():
    counts = Counter(r for r,m in builder('ieud')())
    assert counts['mast']==counts['bronze']==7
    assert counts['leg']==counts['flange']==28
    assert counts['cap']==counts['bed']==14
    assert counts['ash']+counts['slate']+counts['bark']==7*(48*56+4*16*28)
