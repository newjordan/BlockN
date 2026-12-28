from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.geunjeongjeon import dapo
from core.architecture.timber_monuments import builder


def seated(parts):
    for j in range(3):
        shoe,arm,nose,left,right = parts[5*j:5*j+5]
        y,z = .6*j,-.6*(j+1)
        for m,h in [(arm,.2),(nose,.6)]:
            for x,b,d in product((-.15,.15),(h,.4),(-.15,.15)):
                if not np.any(np.all(np.isclose(m.vertices,[x,y+b,z+d]),axis=1)):
                    return False
        if not np.allclose(shoe.bounds.mean(0),[0,y+.1,z+.6]):
            return False
        for ear,s in [(left,-1),(right,1)]:
            if not np.allclose(ear.bounds.mean(0),[s*(.65+.27*j),y+.7,z]):
                return False
    return True


@pytest.mark.parametrize('piece',range(15))
@pytest.mark.parametrize('axis',np.eye(3))
def test_dapo_damage(piece,axis):
    parts = [m for _,m in dapo()]
    assert seated(parts)
    parts[piece].apply_translation(.06*axis)
    assert not seated(parts)


def test_palace():
    counts = Counter(role for role,_ in builder('geunjeongjeon')())
    assert counts['column']==24 and counts['dais']==5
    assert counts['salmi']==counts['shoe']==216 and counts['ear']==432
    assert counts['kawara']==counts['rafter']==counts['roll']==2*((96+64)*24+(64+32)*16)
