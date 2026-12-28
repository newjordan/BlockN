from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.aizu_spiral import saddle, place, LINES
from core.architecture.timber_monuments import builder


def fitted(parts):
    bed,*strings,draw = parts
    for r,m in zip(LINES,strings):
        for p in product((r-.24,r+.24),(-.78,-.44),(-.16,.16)):
            if not all(np.any(np.all(np.isclose(t.vertices,p),axis=1)) for t in (bed,m)):
                return False
    return np.allclose(draw.bounds,[[7.2,-.67,-.05],[16.8,-.55,.05]])


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('offset',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_unseat(index,offset):
    parts = [m for _,m in saddle()]
    assert fitted(parts)
    parts[index].apply_translation(offset)
    assert not fitted(parts)


def test_housing_and_bore():
    bed,*strings,draw = [m for _,m in saddle()]
    assert all(m.is_volume for m in [bed,*strings,draw])
    assert np.isclose(sum(m.volume for m in [bed,*strings,draw]),
                      9.3*.58*.46+3*.48*.28*2+.3*.12*.1)
    for m in [bed,*strings]:
        for p in product(*m.bounds.T[:1],(-.67,-.55),(-.05,.05)):
            assert np.any(np.all(np.isclose(m.vertices,p),axis=1))


def test_continuous_counterflow():
    counts = Counter(role for role,m in builder('aizu_spiral')())
    assert counts['ascent']==counts['return']==3840
    assert counts['saddle']==counts['draw']==160 and counts['stringer']==480
    assert counts['shinbashira']==5 and counts['kawara']==17664
    for r in (8,12,16):
        from core.architecture.kigumi import block
        m = block(r,r+.01,-.16,0,-1,1)
        start,end = [np.where((m.vertices==[r,0,z]).all(axis=1))[0][0] for z in (-1,1)]
        bays = np.array([place(m.copy(),i).vertices[[start,end]] for i in range(160)])
        assert np.allclose(bays[:-1,1],bays[1:,0])
        assert np.allclose(bays[[0,-1],[0,1]],[[r,0,0],[r,48,0]])
        assert np.allclose(bays[32:]-bays[:-32],[0,9.6,0])
