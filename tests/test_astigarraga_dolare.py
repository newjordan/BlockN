from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.astigarraga_dolare import capture, press
from core.architecture.timber_monuments import builder


def seated(parts,t):
    fork,beam,lower,upper = [m for _,m in parts]
    for x,z in product((-10.55,-9.45),(-1.35,-.75,.75,1.35)):
        for key,h,y in [(lower,4.5,5),(upper,7.5,7)]:
            for m in (key,fork):
                for v in (h+t*z,y):
                    assert np.linalg.norm(m.vertices-[x,v,z],axis=1).min()<1e-8
    np.testing.assert_allclose(beam.bounds,[[-12,5,-.75],[12,7,.75]],atol=1e-9)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(capture())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        seated(parts,.07)


@pytest.mark.parametrize('t',[0,.07,.12])
def test_capture(t):
    parts = list(capture(t))
    seated(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(2*2.7*9-2*1.5*5+72+1.1*(4-1.2))


def test_press_train():
    p = list(press())
    stack = [m for r,m in p if r in ('bed','pomace','lath','platen')]
    for a,b in zip(stack,stack[1:]):
        if a.bounds[0,1]!=b.bounds[0,1]:
            assert a.bounds[1,1]==pytest.approx(b.bounds[0,1])
    assert stack[-1].bounds[1,1]==p[1][1].bounds[0,1]
    c = Counter(r for r,m in builder('astigarraga_dolare')())
    assert c['lever']==c['fork']==16 and c['key']==32
    assert c['stave']==1024 and c['kawara']==20400 and c['pomace']==160
