from collections import Counter
from math import tan, pi
import numpy as np
import pytest
from core.architecture.seoul_yong import corbel, well
from core.architecture.timber_monuments import builder


def check(parts,r):
    ring,tail,key = parts
    assert np.allclose(key.bounds,[[-.055,0,-r-.055],[.055,.6,-r+.055]])
    for s in (-1,1):
        for t in (-1,1):
            for m in (ring,tail):
                for y,w in ((.22,.1305),(.38,.0945)):
                    assert np.linalg.norm(m.vertices-[s*w,y,-r+t*.2],axis=1).min()<1e-8
                for y in ((0,.22) if m is ring else (.22,.6)):
                    assert np.linalg.norm(m.vertices-[s*.055,y,-r+t*.055],axis=1).min()<1e-8


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.06)
def test_damage(index,delta):
    parts = [m for _,m in corbel(3.25)]
    check(parts,3.25)
    parts[index].apply_translation(delta)
    with pytest.raises(AssertionError):
        check(parts,3.25)


@pytest.mark.parametrize('level',range(5))
def test_course(level):
    r = 3.25-level*.35
    parts = [m for _,m in corbel(r)]
    check(parts,r)
    assert all(m.is_volume for m in parts)
    gross = 2*r*tan(pi/8)*.4*.38 + .88*.16*(.1305+.0945) + 1.28*.22*.189
    assert sum(m.volume for m in parts)==pytest.approx(gross)


def test_mitres():
    rings = [m for role,m in well() if role=='ring']
    for i,m in enumerate(rings):
        other = rings[i//8*8+(i+1)%8]
        shared = np.linalg.norm(m.vertices[:,None]-other.vertices,axis=2).min(1)<1e-7
        assert shared.sum()==12


def test_court():
    c = Counter(role for role,_ in builder('seoul_yong')())
    assert c['ring']==c['tail']==c['lock']==40
    assert c['flame']==72 and c['column']==56 and c['salmi']==312
    assert c['rafter']==c['roll']==c['kawara']==16896
