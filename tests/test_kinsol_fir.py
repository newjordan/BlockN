from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture import kinsol_fir as rail
from core.architecture.timber_monuments import builder


def register(parts,h,w):
    for n,k in enumerate((-2,-1,1,2)):
        for s,t,u in product((-1,1),repeat=3):
            y = h+3+t*w/2
            z = k*(1.16+.078*(48-y))+u*w/2
            for m,x in [(parts[2*n],.27),(parts[2*n+1],.72),
                        (parts[8+(s>0)],.27),(parts[8+(s>0)],.56)]:
                assert np.linalg.norm(m.vertices-[s*x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('h,w',[(0,.08),(24,.12),(42,.18)])
def test_batter(h,w):
    p = [m for _,m in rail.lift(h,w)]
    register(p,h,w)
    assert all(m.is_volume and m.body_count==1 for m in p)
    assert [m.euler_number for m in p[:10]]==[0,2]*4+[-6,-6]
    assert p[0].volume==pytest.approx(.72**2*6-.18*.7*.72-.54*w*w)
    assert p[8].volume==pytest.approx(.29*(.7*(2*rail.line(2,h+3)+1.7)-4*w*w))


@pytest.mark.parametrize('i,d',list(product(range(10),range(3))))
def test_shift(i,d):
    p = [m for _,m in rail.lift(18)]
    p[i].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        register(p,18,.12)


def test_curve():
    assert builder('kinsol_fir') is rail.members
    c = Counter(r for r,m in rail.members())
    assert c['cap']==41 and c['tie']==480 and c['stringer']==400
    assert c['fir']==c['drift']==2*c['girt']>800
    for i in range(-19,20):
        left,right = [rail.wedge(j,j+1,49.74,.19,.715,.09) for j in (i-1,i)]
        assert len(set(map(tuple,left.vertices)) & set(map(tuple,right.vertices)))==4
