from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.mara_dinti import crib
from core.architecture.timber_monuments import builder


def check(parts,bite):
    for n,(i,j) in enumerate(product(range(2),repeat=2)):
        x,z = (2*i-1)*4,(2*j-1)*4
        low,high,pin = parts[2*j],parts[2*i+1],parts[n+4]
        for m in (low,high):
            for dx,dz,h in product((-.48,-.24,.24,.48),(-.6,.6),(.5,.5+bite)):
                assert np.linalg.norm(m.vertices-[x+dx,h,z+dz],axis=1).min()<1e-9
        for m,ys in [(low,(0,.5)),(high,(.5,1)),(pin,(0,1))]:
            for dx,dz,y in product((-.1,.1),(-.1,.1),ys):
                assert np.linalg.norm(m.vertices-[x+dx,y,z+dz],axis=1).min()<1e-9


@pytest.mark.parametrize('bite',[.12,.22,.32])
def test_seats(bite):
    parts = [m for _,m in crib(4,bite)]
    check(parts,bite)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*1.2*(10.2-1.2))
    assert parts[0].volume==pytest.approx(10.2*1.2-2*(.5*1.2**2-.48*1.2*bite+.04*.5))


@pytest.mark.parametrize('i,k',list(product(range(8),range(3))))
def test_damage(i,k):
    parts = [m for _,m in crib(4)]
    parts[i].apply_translation(.035*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(parts,.22)


def test_transition():
    counts = Counter()
    posts,rails = [],[]
    for role,m in builder('mara_dinti')():
        counts[role] += 1
        if role=='post' and m.bounds[1,2]<-11:
            posts.append(m.bounds)
        if role in ('socket','tooth'):
            rails.append(m.bounds)
    assert counts['pin']==len(posts)==len(rails)==20
    assert counts['kawara']+counts['copper']==13120
    for p in posts:
        for end in (0,1):
            if not end and not p[0,1]:
                continue
            overlap = [np.minimum(p[1],b[1])-np.maximum(p[0],b[0]) for b in rails if abs(b[1-end,1]-p[end,1])<1e-9]
            assert sum(min(a[0],a[2])>.55 for a in overlap)==2
