from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture import sepik_tambaran as hall
from core.architecture.timber_monuments import builder


def fit(parts,w):
    def vertex(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,j in ((-1.5,1),(1.5,4)):
        for s,y,t in product((-1,1),(10,10.4),(-1,1)):
            vertex(parts[0],s*2.3,y,t*.24)
            vertex(parts[j],x+s*.4,y,t*.24)
        for i,a in enumerate((x-.23,x+.23-w)):
            for b,y,t in product((a,a+w),(9.76-w,9.76,10.64,10.64+w),(-1,1)):
                vertex(parts[j],b,y,t*.45)
                vertex(parts[j+i+1],b,y,t*.45)


@pytest.mark.parametrize('w',[.06,.1,.14])
def test_closed_belts(w):
    parts = [m for _,m in hall.frame(10,w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[2,-8,0,0,-8,0,0]
    assert parts[1].volume==pytest.approx(.8*.9*11-.8*.4*.48-4*w*w*.9)
    assert parts[2].volume==pytest.approx(w*((.9+2*w)*(.88+2*w)-.9*.88))


@pytest.mark.parametrize('i,k',list(product(range(7),range(3))))
def test_slip(i,k):
    parts = [m for _,m in hall.frame(10)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.1)


def test_saddle():
    assert builder('sepik_tambaran') is hall.members
    count = Counter()
    ridge = []
    for role,m in hall.members():
        count[role] += 1
        if role=='ridge':
            ridge.append(m.vertices)
    assert count['mast']==38 and count['rattan']==76 and count['rafter']==146
    assert count['board']==5184 and len(ridge)==72
    for a,b in zip(ridge,ridge[1:]):
        assert len(set(map(tuple,a)) & set(map(tuple,b)))==4
    assert ridge[0][:,1].max()-ridge[36][:,1].min()>14
