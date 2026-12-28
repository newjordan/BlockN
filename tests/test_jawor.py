from collections import Counter
import numpy as np
import pytest
from core.architecture.jawor import strain, BENTS
from core.architecture.timber_monuments import builder


def fits(beam,post,*pins):
    for pin in pins:
        for m,length in ((beam,.18),(post,.4)):
            corners = pin.vertices.copy()
            corners[:,2] += np.sign(pin.centroid[2]-corners[:,2])*(.58-length)
            if not all(np.isclose(m.vertices,p).all(1).any() for p in corners):
                return False
    return True


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('side',[1,4])
@pytest.mark.parametrize('part',range(4))
def test_joint(axis,side,part):
    parts = [m for _,m in strain(0)]
    joint = [parts[0],*parts[side:side+3]]
    assert fits(*joint)
    joint[part].apply_translation(axis*.05)
    assert not fits(*joint)


def test_attic():
    for z in BENTS:
        parts = [m for _,m in strain(z)]
        assert sum(m.volume for m in parts)==pytest.approx(
            2*7*.8*.8+9.2*.8*.8+2*.15*.6*.36+4*.36*.16*.11)
    c = Counter(r for r,m in builder('jawor')())
    assert c['queen']==26 and c['peg']==52 and c['seat']==238
    assert c['ash']+c['smoke']+c['slate']==16120
