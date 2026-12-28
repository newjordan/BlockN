from collections import Counter
import numpy as np
import pytest
from core.architecture.rantepao import fork, roof, SEAT, SLOPE
from core.architecture.timber_monuments import builder


def engaged(parts):
    jaw,blade,*pins = parts
    for pin in pins:
        for x in (-.46,-.18,.18,.46):
            for p in pin.vertices[pin.vertices[:,0]==pin.bounds[0,0]]:
                end = pin.vertices[pin.vertices[:,0]==pin.bounds[1,0]]
                other = end[np.argmin(np.linalg.norm(end[:,1:]-p[1:],axis=1))]
                q = p+(other-p)*((x-p[0])/(other[0]-p[0]))
                for stock in ([jaw,blade] if abs(x)<.2 else [jaw]):
                    if not np.isclose(stock.vertices,q,atol=1e-8).all(1).any():
                        return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(i,delta):
    parts = [m for _,m in fork()]
    assert engaged(parts)
    parts[i].apply_translation(delta)
    assert not engaged(parts)


def test_fill():
    parts = [m for _,m in fork()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.92*2.2+.36*(.6+SLOPE/2)+2*.04*(1.4-.92))


def test_seats():
    stock = list(roof())
    for s in (-1,1):
        def pick(r):
            return next(m for role,m in stock if r==role and abs(m.bounds.mean(0)[2]-s*11.5)<.01)
        mast,jaw,blade,spine = map(pick,['mast','jaw','blade','spine'])
        assert mast.bounds[1,1]==pytest.approx(jaw.bounds[0,1])
        for x,y,z in blade.vertices:
            if y>SEAT+1.3:
                a,b = [spine.vertices[abs(spine.vertices[:,2])==k,1].min() for k in (11,12)]
                assert y==pytest.approx(a+(b-a)*(abs(z)-11))


def test_bowl():
    c = Counter(role for role,_ in builder('rantepao')())
    assert c['mast']==c['jaw']==c['blade']==14 and c['drift']==28
    assert c['reed']+c['straw']==23520 and c['buffalo']==1792
    assert c['step']==160 and c['pile']==105
