from collections import Counter
import numpy as np
import pytest
from core.architecture.gozabune import chine, port
from core.architecture.timber_monuments import builder


def fits(parts):
    stock = []
    for _,mesh in parts:
        v = mesh.vertices.copy()
        v[:,1] -= 3.64+.4*(v[:,2]+5)
        stock.append(v)
    left,right,bed,cap,l,r,out,inside,blade,key = stock
    lo,hi = (lambda v:v.min(0)),(lambda v:v.max(0))
    if not np.allclose([v[:,0].mean() for v in (bed,cap,out,inside,blade,key)],0):
        return False
    if not np.allclose([v[:,1].mean() for v in (left,right,out,inside,blade,key)],0):
        return False
    # Compare the actual cut faces, including taper at both loom surfaces.
    for a,b,axis in [(left,l,0),(r,right,0),(bed,l,1),(l,cap,1),(bed,r,1),(r,cap,1),
                     (l,key,0),(key,r,0),(blade,out,2),(key,inside,2)]:
        if not np.isclose(hi(a)[axis],lo(b)[axis]):
            return False
    if not np.allclose([lo(left)[2],lo(right)[2],lo(cap)[2],lo(bed)[2]],hi(key)[2]):
        return False
    for y in (-.15,.15):
        toe,head = [key[np.isclose(key[:,1],h),2].min() for h in (-.5,.5)]
        if not np.isclose(out[np.isclose(out[:,1],y),2].max(),toe+(head-toe)*(y+.5)):
            return False
    return True


@pytest.mark.parametrize('piece',range(10))
@pytest.mark.parametrize('axis',np.eye(3))
def test_port_damage(piece,axis):
    parts = list(port())
    assert fits(parts)
    parts[piece][1].apply_translation(.05*axis)
    assert not fits(parts)


def test_scarf():
    stock = [m.vertices for _,m in chine()]
    for a,b in zip(stock,stock[1:]):
        assert np.allclose(a[4:],b[:4])
        assert np.isclose(np.ptp(a[4:,0]),1.8)
        assert not np.allclose(a[4:],b[:4]+[0,.04,0])


def test_barge():
    counts = Counter(role for role,_ in builder('gozabune')())
    assert counts['cotter']==counts['blade']==40
    assert counts['chine']==8 and counts['strake']==960
    assert counts['kawara']>10000
    for draw in (.25,1,2):
        stock = dict(port(draw))
        assert 'cotter' not in stock
        assert stock['blade'].bounds[1,2] < stock['lip'].bounds[0,2]
