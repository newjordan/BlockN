from collections import Counter
import numpy as np
import pytest
from core.architecture.maramures_fair import bent, members
from core.architecture.timber_monuments import builder


def check(parts):
    tie = parts[0]
    for fork,pin in zip(parts[1::2],parts[2::2]):
        for p in pin.vertices:
            if abs(p[0])<=.5:
                host = fork if abs(p[0]) in (.0,.4,.5) else tie
                assert np.linalg.norm(host.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for _,m in bent()]
    check(parts)
    parts[part].apply_translation(.025*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts)


def test_draw():
    parts = [m for _,m in bent()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(18+2*.44*.18**2)
    assert np.ptp(parts[2].bounds[:,1])==pytest.approx(.196)
    parts[2] = list(bent(0))[2][1]
    with pytest.raises(AssertionError):
        check(parts)


def test_street():
    assert builder('maramures_fair') is members
    counts = Counter()
    boards = []
    for role,m in members():
        counts[role]+=1
        if role=='board':
            boards.append(m.bounds[:,0])
    assert counts['spire']==5 and counts['fork']==counts['pin']==72
    assert counts['carving']==2800 and counts['kawara']>50000
    assert len(boards)==325 and np.allclose(np.array(boards)[:-1,1],np.array(boards)[1:,0])
