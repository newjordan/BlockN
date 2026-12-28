from collections import Counter
from math import sin, cos, pi
import numpy as np
import pytest
from core.architecture.inle import loom, rocker
from core.architecture.timber_monuments import builder


def aligned(stock,a):
    for s in (-1,1):
        u = [m for role,m in stock if role=='standard' and m.centroid[0]*s>0][0]
        for y in (.5,2.5):
            bar = next(m for role,m in stock if role=='balance' and m.centroid[0]*s>0
                       and abs(m.centroid[1]-y)<.4)
            for d in (-.64,0,.64):
                h,z = y+d*sin(a),d*cos(a)
                def eye(m,x):
                    v = m.vertices
                    ring = v[np.isclose(np.hypot(v[:,1]-h,v[:,2]-z),.064)]
                    return len(ring)==96 and np.allclose(ring.mean(0),[x,h,z])
                if not eye(bar,s):
                    return False
                if d:
                    u2 = next(m for role,m in stock if role=='heald' and m.centroid[0]*s>0
                              and m.centroid[2]*d>0)
                    if not eye(u2,s*.85):
                        return False
                elif not eye(u,s*1.15):
                    return False
                p = [m for role,m in stock if role==('pin' if d else 'pivot')
                     and np.allclose(m.bounds.mean(0),[s*(.925 if d else 1.075),h,z])]
                if len(p)!=1 or not np.allclose(p[0].extents,[.34,.124,.124]):
                    return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('role',['balance','standard','pin','pivot','heald'])
def test_damage(role,axis):
    stock = list(loom(.28))
    assert aligned(stock,.28)
    next(m for r,m in stock if r==role).apply_translation(axis*.025)
    assert not aligned(stock,.28)


def test_cycle():
    m = rocker(1)
    assert m.is_volume and m.euler_number==-4
    assert m.volume==pytest.approx(.14*(1.6*.32-3*24*.064**2*sin(pi/24)))
    for a in np.linspace(-.32,.32,65):
        stock = list(loom(a))
        assert aligned(stock,a)
        assert min(m.bounds[0,1] for r,m in stock if r!='standard')>.09
        assert sum(m.bounds.mean(0)[1] for r,m in stock if r=='eye')==pytest.approx(111)
    with pytest.raises(ValueError):
        list(loom(.33))


def test_precinct():
    c = Counter(r for r,_ in builder('inle')())
    assert c['spire']==5 and c['pile']==269 and c['kusabi']==140
    assert c['heald']==c['balance']==144 and c['treadle']==72
    assert c['eye']==c['silk']==2664 and c['pin']==288 and c['pivot']==144
