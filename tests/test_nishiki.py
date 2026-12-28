from collections import Counter
import numpy as np
import pytest
from core.architecture.nishiki import saddle
from core.architecture.timber_monuments import builder


def fits(beam,*pairs):
    def shares(a,b,n):
        return sum(np.isclose(a.vertices,p).all(1).any() for p in b.vertices)==n
    return all(shares(beam,post,16) and shares(post,key,12)
               for post,key in zip(pairs[::2],pairs[1::2]))


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_register(part,axis):
    joint = [m for _,m in saddle()]
    assert fits(*joint)
    joint[part].apply_translation(.03*axis)
    assert not fits(*joint)


def test_crossing():
    c = Counter()
    joint = []
    for r,m in builder('nishiki')():
        c[r] += 1
        if r in ('saddle','drop','lock'):
            joint.append(m)
            if len(joint)==5:
                assert fits(*joint)
                joint.clear()
    assert not joint and c['saddle']==60 and c['lock']==c['drop']==120
    assert c['kawara']==12000 and c["transom"]==65 and c["deck"]==720 and c['rafter']==720
