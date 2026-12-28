from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gdansk import bin_frame, loft
from core.architecture.timber_monuments import builder


def registered(parts):
    # Probe either side of both haunches, bore walls and lap plane at all corners.
    if any(not np.allclose(m.bounds[:,1],[0,2.69]) for m in parts[4:]):
        return False
    offsets = [-.18,-.14,-.07,-.03,.03,.07,.14,.18]
    p = np.array(list(product(offsets,[.02,.16,.2,.34],offsets)))
    x,y,z = abs(p).T
    expected = np.where((x<.05)&(z<.05),3,np.where((z<.16)&((x>.16)|(y<.18)),1,
                        np.where(x<.16,2,0)))
    for i,j in product(range(2),repeat=2):
        q = p+[(2*i-1)*3,0,(2*j-1)*4]
        for label,m in enumerate((parts[2*j],parts[2*i+1],parts[4+2*i+j]),1):
            d = m.triangles[None]-q[:,None,None,:]
            a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
            inside = abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
            if not np.array_equal(inside,expected==label):
                return False
    return True


@pytest.fixture(scope='module')
def joint():
    stock = list(bin_frame())
    parts = [stock[i][1] for i in (0,7,14,21,28,29,30,31)]
    assert all(m.is_volume and m.body_count==1 for _,m in stock)
    assert [m.euler_number for m in parts]==[-2]*4+[2]*4
    assert registered(parts)
    return parts


@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.06*axis)
    assert not registered(parts)


def test_port():
    counts = Counter(role for role,m in builder('gdansk')())
    assert counts['grain']==84 and counts['drift']==336
    assert counts['saddle']==counts['return']==1176
    assert counts['kawara']==13824 and counts['boom']==6 and counts['sack']==9


def test_rafter_seats():
    seats = [m for r,m in loft() if r=='queen']
    assert len(seats)==60
    for m in seats:
        x,y,z = m.vertices[m.vertices[:,1]>0].T
        np.testing.assert_allclose(y,12.55-1.32*abs(x))
