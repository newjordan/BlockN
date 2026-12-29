from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hardanger_naust import course, knee
from core.architecture.timber_monuments import builder


def seat(parts,t):
    left,right,foot,head,key,brace = [m for _,m in parts]
    for m,z in ((left,-.5),(right,.3)):
        np.testing.assert_allclose(m.bounds,[[-.6,0,z],[.6,8,z+.2]])
    for x,z in product((-.6,.6),(-.3,.3)):
        for m,y in ((foot,3.5),(head,4.5+(.08 if x<0 else t)),
                    (key,4.5),(key,4.5+(.08 if x<0 else t))):
            assert np.linalg.norm(m.vertices-[x,x+y,z],axis=1).min()<1e-8
    np.testing.assert_allclose(brace.bounds,[[-1,2.5,-.3],[4.5,8,.3]])


@pytest.mark.parametrize('i,d',list(product(range(6),range(3))))
def test_shift(i,d):
    parts = list(knee())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        seat(parts,.18)


@pytest.mark.parametrize('t',[.1,.18,.24])
def test_stock(t):
    parts = list(knee(t))
    seat(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(1.2*8+.6*(5-1.2))


def test_lands():
    for i in range(39):
        for m in (course(i),course(i+1)):
            for dx,z in product((0,.1),(-.2,.2)):
                p = [.4*(i+1)+dx,.11,z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


def test_shed():
    c = Counter(r for r,m in builder('hardanger_naust')())
    assert c['knee']==c['kusabi']==c['heel']==50
    assert c['arch']==2000 and c['keel']==4 and c['cradle']==64
    assert c['kawara']+c['tar']>=14400
