from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.echigo import harness, loom
from core.architecture.timber_monuments import builder


def seated(parts):
    head,foot,*rest = parts
    def has(m,p):
        return np.min(np.linalg.norm(m.vertices-p,axis=1))<1e-8
    for s,stile,key in [(-1,*rest[:2]),(1,*rest[2:])]:
        for d,z,y in product((-1,1),(-.05,.05),(.4,.6)):
            if not all(has(m,[s*.86+d*(.05+.1*(y-.4)),y,z]) for m in (head,stile)):
                return False
            if not has(stile,[s*.86+d*(.01+.1*(y-.4)),y,z]):
                return False
            h = .66 if y==.6 else y
            if not has(key,[s*.86+d*(.01+.1*(h-.4)),h,z]):
                return False
        if not has(foot,[s*.95,-.4,.09]) or not has(stile,[s*.95,-.4,.09]):
            return False
    return True


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    parts = [m for _,m in harness()]
    assert seated(parts)
    parts[i].apply_translation(.02*axis)
    assert not seated(parts)


def test_jacks():
    for h in np.linspace(0,.16,17):
        arms = [m for r,m in loom(h) if r=='jack']
        assert len(arms)==4
        for arm in arms:
            assert arm.volume==pytest.approx(4*np.sin(np.pi/4)*.05**2*.64)
    with pytest.raises(ValueError):
        list(loom(.17))


def test_district():
    c = Counter(r for r,m in builder('echigo')())
    assert c['head']==144 and c['stile']==c['wedge']==288
    assert c['kawara']==7488 and c['heddle']==1728
    assert c['girder']==24 and c['tread']==180
