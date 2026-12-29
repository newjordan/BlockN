from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.halsing_fiol import bent
from core.architecture.timber_monuments import builder


def check(parts,slope):
    tie,strut,*pairs = parts
    for s,queen,key in [(-1,*pairs[:2]),(1,*pairs[2:])]:
        def corner(m,x,y,z):
            assert np.linalg.norm(m.vertices-[6*s+x,y,z],axis=1).min()<1e-9
        for x,y,z in product((-.32,.32),(14,15),(-.24,.24)):
            for m in (tie,queen):
                corner(m,x,y,z)
        for x,z in product((-.14,.14),(-.24,.24)):
            corner(queen,x,13.58+slope*z,z)
            corner(queen,x,14,z)
            for end in (-.96,.96):
                corner(key,x,13.58+slope*end,end)
                corner(key,x,14,end)
        for y,z in product((20.6,21.1),(-.35,.35)):
            corner(strut,-s*.5,y,z)


@pytest.mark.parametrize('slope',[.04,.08,.14])
def test_tusk(slope):
    parts = [m for _,m in bent(slope)]
    check(parts,slope)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        32+11*.5*.7+2*(6.4*.92+.64*.48+.28*.42*(1.92-.48)))


@pytest.mark.parametrize('i,k',list(product(range(6),range(3))))
def test_damage(i,k):
    parts = [m for _,m in bent()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(parts,.08)


def test_hangers():
    counts = Counter()
    seats = []
    for role,m in builder('halsing_fiol')():
        counts[role] += 1
        if role=='rafter':
            x,y,z = m.vertices.T
            assert min(y+.6*abs(x))==pytest.approx(25)
        if role=='queen':
            x,y,z = m.vertices.T
            assert np.allclose((y+.6*abs(x))[y>21],25)
        if role=='string' and m.bounds[0,1]==13:
            seats.append(m.bounds)
    assert counts['tie']==21 and counts['queen']==counts['tusk']==counts['rafter']==42
    assert counts['slate']+counts['ash']==8704 and counts['light']==330
    assert len(seats)==2 and all(b[1,1]==14 and abs(b[:,2]).max()<.5 for b in seats)
