"""Bearing and passage checks on actual gantries and bridge solids."""
import numpy as np
from core.architecture.garan import block, kairo, taikobashi


def seated(upper, lower):
    for lo,hi in upper:
        if not any(abs(lo[1]-b[1]) < 1e-7 and
                   min(np.minimum(hi,b)[::2]-np.maximum(lo,a)[::2]) > .01
                   for a,b in lower):
            return False
    return True


def test_cloister_bearing_chain():
    stock = {}
    for role,m in kairo():
        stock.setdefault(role,[]).append(m.bounds)
    assert len(stock['king']) == 72
    assert len(stock['hashira']) == 144
    for upper,lower in [('hashira','pad'),('plate','hashira'),('king','nuki'),('ridgebeam','king')]:
        assert seated(stock[upper],stock[lower])
        assert not seated(stock[upper],stock[lower][1:])


def test_four_arms_clear_at_turns():
    obstacles = [m.bounds for _,m in kairo() if m.bounds[0,1]<2.3 and m.bounds[1,1]>0]
    def clear(bounds):
        for i in range(4):
            for a,b in (((-41,-15),(15,41)) if not i else ((-41,41),)):
                for lo,hi in bounds:
                    x,z = (lo[::2]+hi[::2])/2
                    w,d = (hi[::2]-lo[::2])/2
                    for _ in range(i):
                        x,z,w,d = z,-x,d,w
                    if x+w>a and x-w<b and abs(z+40)<1+d:
                        return False
        return True
    assert clear(obstacles)
    assert not clear(obstacles+[block(39,41,0,2,38,40).bounds])


def test_bridge_continuous_springing_to_springing():
    stock = list(taikobashi())
    def chain(parts):
        for x in (-2,0,2):
            ribs = [m for role,m in parts if role=='rib' and abs(m.bounds.mean(0)[0]-x)<.01]
            z,y = -8,.04
            for rib in ribs:
                v = rib.vertices
                if not np.allclose([v[:,2].min(),v[v[:,2]==z,1].min(initial=10)], [z,y]):
                    return False
                z = v[:,2].max()
                y = v[v[:,2]==z,1].min()
            if not np.allclose([z,y],[8,.04]):
                return False
        return True
    assert chain(stock)
    assert not chain([(r,m) for r,m in stock if r!='rib' or m.bounds[0,2]!=0])
