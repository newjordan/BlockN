from collections import Counter
import numpy as np
import pytest
from core.architecture.yamaboko import journal
from core.architecture.timber_monuments import builder


def seated(parts):
    shaft,nave,key,stop = parts
    for stock,pin,axis in [(shaft,key,1),(nave,key,1),(shaft,stop,2)]:
        a,b = pin.bounds.copy()
        if pin is key:
            if stock is shaft:
                b[1] = a[1]+.1
            else:
                a[1] = b[1]-.1
                b[0] -= .5
        else:
            a[axis] += .54
            b[axis] -= .54
        for xyz in np.where(np.indices((2,2,2)).reshape(3,-1).T,b,a):
            if np.min(np.linalg.norm(stock.vertices-xyz,axis=1))>1e-7:
                return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_shift(index,axis):
    parts = [m for _,m in journal()]
    assert seated(parts)
    parts[index].apply_translation(axis*.04)
    assert not seated(parts)


def test_removal():
    shaft,nave,key,stop = [m for _,m in journal()]
    assert shaft.volume==pytest.approx(3.4*.84**2+1.5*(.36-.02)-.04*.6)
    assert nave.volume==pytest.approx(1.44-.36-.02)
    assert shaft.euler_number==nave.euler_number==0
    assert clash(nave,stop,0,.3)
    assert not clash(stop,shaft,2,1.6)
    assert not clash(stop,nave,2,1.6)
    assert not clash(key,shaft,0,1.6)
    assert not clash(key,nave,0,1.6)
    assert not clash(nave,shaft,0,1.6)


def cells(mesh):
    # Rectilinear cuts: classify open cells by winding at each midpoint.
    axes = [np.unique(a) for a in mesh.vertices.T]
    lo,hi = [np.stack(np.meshgrid(*grid),-1).reshape(-1,3) for grid in
             ([a[:-1] for a in axes],[a[1:] for a in axes])]
    a,b,c = (mesh.triangles[None]-((lo+hi)/2)[:,None,None,:]).transpose(2,0,1,3)
    def dot(u,v):
        return (u*v).sum(-1)
    x,y,z = [np.linalg.norm(v,axis=-1) for v in (a,b,c)]
    angle = np.arctan2(dot(a,np.cross(b,c)),x*y*z+dot(a,b)*z+dot(b,c)*x+dot(c,a)*y)
    keep = abs(angle.sum(1))>np.pi
    return lo[keep],hi[keep]


def clash(moving,fixed,axis,stroke):
    a,b = cells(moving)
    c,d = cells(fixed)
    b[:,axis] += stroke
    return np.any(np.all(np.minimum(b[:,None],d)-np.maximum(a[:,None],c)>1e-8,axis=2))


def test_ascent():
    counts = Counter()
    for role,m in builder('yamaboko')():
        counts[role]+=1
        if role=='tyre':
            assert m.bounds[0,1]>= (4 if m.centroid[2]>10 else 0)-1e-7
    assert counts['shaft']==counts['nave']==counts['stop']==counts['feather']==20
    assert counts['kawara']==13312 and counts['heart']==32 and counts['mast']==5 and counts['stud']==52
