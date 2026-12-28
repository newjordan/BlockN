from collections import Counter
import numpy as np
import pytest
from core.architecture.bizkaia import crosshead, drive
from core.architecture.timber_monuments import builder


def check(parts):
    a,b,stock,lid,*rest = parts
    assert all(m.is_volume for m in parts)
    for m,s in [(a,1),(b,-1)]:
        assert np.allclose(m.bounds.mean(0),[0,0,s*.55])
    assert np.allclose(lid.bounds,[[-1.8,.6,-1.8],[1.8,.9,1.8]])
    assert np.allclose(stock.bounds,[[-2.8,-.9,-1.8],[2.8,.6,1.8]])
    for s,rail,pin in [(-1,*rest[:2]),(1,*rest[2:])]:
        assert np.allclose(rail.bounds.mean(0),[2.3*s,0,-14.5])
        for y in [-.4,0,.4]:
            for x in [2.2,2.4]:
                for z in [-.1,.1]:
                    target = [s*(x-(.025 if y==0 else 0)),y,z]
                    for m in ([stock,pin,rail] if y else [stock,pin]):
                        assert np.linalg.norm(m.vertices-target,axis=1).min()<1e-8
    # Remove the square die pocket and throats; include projecting pin ends.
    assert sum(m.volume for m in parts[2:])==pytest.approx(
        3.6**2*1.8-2.2**2*1.2-1.2**2*.6+2*(35*1.8+.4*.04))


@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,shift):
    parts = [m for _,m in crosshead()]
    check(parts)
    parts[index].apply_translation(shift)
    with pytest.raises(AssertionError):
        check(parts)


def test_stroke():
    bore = np.vstack([m.vertices[:297] for r,m in crosshead() if r=='die'])
    for t in np.linspace(-1,1,33):
        p = dict(drive(t))
        v = p['screw'].vertices[:-2]
        def keyed(v):
            x,y,z = v.T
            return {(round(h,6),round(c/r,6),round(d/r,6)):r for h,c,d,r in zip(y,x,z,np.hypot(x,z))}
        screw = keyed(v)
        assert all(abs(r-screw[k]-.012)<1e-8 for k,r in keyed(bore).items())
        assert p['weight'].bounds[0,1]>-8 and p['bar'].bounds[0,1]>.9


def test_court():
    c = Counter(r for r,_ in builder('bizkaia')())
    assert c['lever']==c['stock']==c['lid']==5 and c['pin']==c['die']==10
    assert c['hashira']==140 and c['kusabi']==280 and c['rafter']==1120
    assert c['clay']+c['rust']+c['ochre']==35840
