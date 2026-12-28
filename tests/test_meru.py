from collections import Counter
import numpy as np
import pytest
from core.architecture.meru import collar
from core.architecture.timber_monuments import builder


def registered(parts):
    for i,pin in enumerate(parts[1::2]):
        for j,half in ((i,1),((i+1)%4,0)):
            v = parts[2*j].vertices-pin.bounds.mean(0)
            bore = v[np.max(abs(v[:,::2]),axis=1)<.2]
            if len(bore)!=8 or not np.allclose(abs(bore[:,::2]),.08):
                return False
            if not np.allclose(sorted(bore[:,1]),[.3*(half-1)]*4+[.3*half]*4):
                return False
    return True


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('axis',np.eye(3))
def test_broken_ring(part,axis):
    parts = [m for _,m in collar(8)]
    assert registered(parts)
    parts[part].apply_translation(.06*axis)
    assert not registered(parts)


def test_court():
    counts = Counter()
    joints = []
    for role,m in builder('meru')():
        counts[role]+=1
        if role in ('lap','peg'):
            joints.append(m)
    assert counts['lap']==counts['peg']==counts['teak']==60
    assert counts['screen']==720 and counts['spire']==5
    assert counts['rafter']==10*counts['fringe']>17000
    for i in range(0,120,8):
        assert registered(joints[i:i+8])
        # Complete rectangular perimeter without loss of material at the laps.
        assert sum(m.volume for m in joints[i:i+8])==pytest.approx((3.84**2-2.56**2)*.6)
