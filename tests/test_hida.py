from collections import Counter
import numpy as np
import pytest
from core.architecture.hida import chair
from core.architecture.timber_monuments import builder


def seated(parts):
    # Check the actual cut faces: tie channel on both jaws, through pin
    # socket, and registration of the head against the outside face.
    a,b,t,p = parts
    for m,s in [(a,-1),(b,1)]:
        v = m.vertices*[1,1,s]
        if not np.allclose([v.min(0),v.max(0)],[[-.24,0,0],[.24,.48,.36]]):
            return False
        for x in (-.08,.08):
            for y in (.08,.2):
                for z in (0,.36):
                    if not np.any(np.isclose(v,[x,y,z]).all(1)):
                        return False
    bore = t.vertices[np.isclose(abs(t.vertices[:,0]),.04)&(t.vertices[:,2]>=.35)&(t.vertices[:,2]<.49)]
    return (len(bore)==8 and np.allclose([bore.min(0),bore.max(0)],
            [[-.04,.08,.36],[.04,.2,.44]]) and np.allclose(p.bounds,[[-.04,.01,.36],[.04,.29,.44]])
            and np.isclose(t.bounds[0,2],-.48))


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in chair()]
    assert seated(parts)
    parts[index].apply_translation(.03*axis)
    assert not seated(parts)


def test_switchbacks():
    counts = Counter()
    rails = []
    for role,m in builder('hida')():
        counts[role] += 1
        if role=='iron' and m.extents[0]>8:
            rails.append(m.bounds)
    assert counts['jaw']==864 and counts['pin']==counts['tie']==432
    assert counts['mast']==114 and counts['kawara']==12480 and counts['drum']==6
    for i in range(3):
        end = i%2 ^ 1
        for run,table in zip(rails[4*i:4*i+2],rails[4*i+2:4*i+4]):
            assert np.isclose(run[end,0],table[1-end,0])
            assert np.allclose(run[:,2],table[:,2])
            assert np.isclose(run[1,1],table[1,1])
            if i<2:
                assert np.isclose(table[1,1],rails[4*i+4][0,1]+.21)
