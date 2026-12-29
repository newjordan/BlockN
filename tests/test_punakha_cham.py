from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.punakha_cham import lift, LANES, HEELS
from core.architecture.timber_monuments import builder


def fit(parts,w):
    for i,z in enumerate(LANES):
        for j,x in enumerate(HEELS):
            for d,s in product((-.22,0,.22),(-1,1)):
                for k,ys in ((i,[0,.8]),(9+10*j,[.8,1.2]),(10+i+10*j,[0,.8,1.2])):
                    for y in ys:
                        p = [x+s*(w+.45*abs(d)),y,z+d]
                        assert np.linalg.norm(parts[k].vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('w',[.06,.1,.16])
def test_course(w):
    parts = [m for _,m in lift(0,w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[0].euler_number==-2 and parts[9].euler_number==-16
    assert sum(m.volume for m in parts[:29])==pytest.approx(9*.8*.8*17+2*.4*12.8)


@pytest.mark.parametrize('i,k',list(product((0,9,10,19,20),range(3))))
def test_damage(i,k):
    parts = [m for _,m in lift(7)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.1)


def test_bearings():
    for n in range(8):
        beam = next(lift(n))[1]
        for role,m in lift(n):
            if role=='bolster':
                assert beam.bounds[0,0]<m.bounds[0,0]<m.bounds[1,0]<32
                assert np.isclose(beam.bounds[1,1],m.bounds[0,1])
    c = Counter(r for r,m in builder('punakha_cham')())
    assert c['cypress']==144 and c['butterfly']==288 and c['bolster']==72
    assert c['drop']==9 and c['stringer']==18 and c['kawara']==11440
