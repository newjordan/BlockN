from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.mudejar import hammer, star
from core.architecture.timber_monuments import builder


def seated(parts):
    # All corners of both through mortises and transverse pin channels.
    post = parts[0]
    def corners(m,x,y,z):
        return all(np.any(np.linalg.norm(m.vertices-p,axis=1)<1e-8)
                   for p in product(x,y,z))
    for h,arm,pin in zip((9,12),parts[1::2],parts[2::2]):
        for m in (post,arm):
            if not corners(m,[-.09,.09],[h-.09,h+.09],[-.18,.18]):
                return False
        if not corners(post,[-.5,.5],[h-.32,h+.32],[-.18,.18]):
            return False
        if not corners(pin,[-.09,.09],[h-.09,h+.09],[-.68,.68]):
            return False
    return True


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in hammer()]
    assert seated(parts)
    parts[index].apply_translation(.05*axis)
    assert not seated(parts)


def test_weave():
    rails = [m for r,m in star() if r in ('lapis','gold')]
    for i in range(8):
        low,high = rails[3*i],rails[(3*i+5)%24]
        # Evaluate actual rail faces at the crossing centre, not their far ends.
        theta = (i+.5)*np.pi/4
        x,z = 1.28/np.cos(np.pi/8)*np.array([np.cos(theta),-np.sin(theta)])
        def heights(m):
            # Average the two parallel faces by fitting at all four plan corners.
            a = np.column_stack((m.vertices[:,[0,2]],np.ones(8)))
            plane = np.linalg.lstsq(a,m.vertices[:,1],rcond=None)[0]
            return [x,z,1]@plane + (m.vertices[:,1]-a@plane)
        assert heights(low).max()+.1 < heights(high).min()


def test_palace():
    counts = Counter(r for r,m in builder('mudejar')())
    assert counts['standard']==78 and counts['arm']==counts['pin']==156
    assert counts['panel']==204 and counts['lapis']==204*12+24
    assert counts['kawara']==3*(5200-256)
    assert counts['curb']==24 and counts['green']==4800
