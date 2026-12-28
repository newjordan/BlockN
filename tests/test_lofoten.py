from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.lofoten import knee
from core.architecture.timber_monuments import builder


def fits(parts):
    for fork,pin in zip(parts[:2],parts[3:]):
        if not np.isclose(pin.bounds[:,2].sum(),0):
            return False
        for mesh,depth in ((fork,.42),(parts[2],.16)):
            if not all(np.isclose(mesh.vertices,[x,y,z]).all(1).any()
                       for x,y,z in product(*pin.bounds[:,:2].T,(-depth,depth))):
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('part',range(5))
def test_shift(part,axis):
    parts = [m for _,m in knee()]
    assert fits(parts)
    parts[part].apply_translation(.06*axis)
    assert not fits(parts)


def test_naust():
    counts = Counter(role for role,m in builder('lofoten')())
    assert counts['crook']==counts['stave']==counts['tie']==34
    assert counts['trenail']==68 and counts['futtock']==544
    assert counts['purlin']==32 and counts['king']==17
    assert counts['fore']==counts['aft']==2 and counts['crest']==24
