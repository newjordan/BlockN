from collections import Counter
import numpy as np
import pytest
from core.architecture.capecoast import clamp, launch
from core.architecture.timber_monuments import builder


def seated(parts):
    bed,*rest = parts
    for s,dog,key in [(-1,*rest[:2]),(1,*rest[2:])]:
        for z in (-.16,.16):
            for y in (0,.36):
                for pair,x in [((bed,dog),.38),((dog,key),.76-y/4.5),((key,bed),.9)]:
                    for m in pair:
                        if not np.any(np.linalg.norm(m.vertices-[s*x,y,s*z],axis=1)<1e-9):
                            return False
    return True


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in clamp()]
    assert seated(parts)
    parts[i].apply_translation(.025*d)
    assert not seated(parts)


def test_drive():
    parts = [m for _,m in clamp()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*.36*.72+2*.42*.5*.32)
    for s,key in zip((-1,1),parts[2::2]):
        for travel in np.linspace(0,.36,65):
            # Withdraw upward past both the tapered foot and vertical cheek.
            x,y,z = key.vertices.T
            assert np.all(s*x>=.76-np.minimum(y+travel,.36)/4.5-1e-9)
            assert np.all(s*x<=.9)


def test_bearings():
    group = list(launch())
    runner = next(m for r,m in group if r=='runner')
    assert np.allclose(runner.bounds,[[-.26,.36,-8],[.26,.95,8]])
    for r,m in group:
        if r=='bed':
            assert m.bounds[1,1]==runner.bounds[0,1]
        if r=='dog':
            assert min(abs(m.vertices[:,0]))==.26
    c = Counter(r for r,_ in builder('capecoast')())
    assert c['runner']==6 and c['dog']==c['key']==96 and c['bed']==48
    assert c['arch']==432 and c['pile']==480 and c['lath']==4032
