from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.ieud_furca import cage, TOWERS
from core.architecture.timber_monuments import builder


def seated(parts,f):
    for i,j in product(range(2),repeat=2):
        a,b = parts[2*i][1],parts[2*j+1][1]
        for u,v,y,d in product((-1,1),(-1,1),(-.6,0),(0,1)):
            p = [(2*j-1)*3.6+u*.29+v*(.14+d*f),y,(2*i-1)*(3+d)]
            for m in (a,b):
                assert np.min(np.linalg.norm(m.vertices-p,axis=1))<1e-9


@pytest.mark.parametrize('f',[.04,.074,.1])
def test_blind_tails(f):
    parts = list(cage(f))
    seated(parts,f)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(2*(8.8*1.4+1.1*.6*6))


@pytest.mark.parametrize('i,j',list(product(range(4),range(3))))
def test_unseat(i,j):
    parts = list(cage())
    parts[i][1].apply_translation(np.eye(3)[j]*.075)
    with pytest.raises(AssertionError):
        seated(parts,.074)


def test_bell_bearings():
    roles = Counter()
    forks,yokes = [],[]
    for r,m in builder('ieud_furca')():
        roles[r]+=1
        if r=='fork':
            forks.append(m.bounds)
        if r=='yoke':
            yokes.append(m.vertices)
    assert roles['web']==roles['fork']==10 and roles['mast']==20
    assert roles['seat']==120 and roles['kawara']==5*23*4*(5+30)
    for i,((x,hz,h),verts) in enumerate(zip(TOWERS,yokes,strict=True)):
        for s,(lo,hi) in zip((-1,1),forks[2*i:2*i+2],strict=True):
            p = [x+s*4,h,hz]
            assert hi[1]==pytest.approx(h)
            assert np.all(lo<=p) and np.all(hi>=p)
            assert np.min(np.linalg.norm(verts-p-[0,0,.5],axis=1))<1e-8
