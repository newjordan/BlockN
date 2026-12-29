from collections import Counter
import numpy as np
import pytest
from core.architecture.jinju_deung import saddle, bridge
from core.architecture.timber_monuments import builder


def seated(parts):
    a,b,pin = parts
    for m in (a,b):
        for p in pin.vertices:
            if (m is a and p[1]<=2.62) or (m is b and 2.62<=p[1]<=3):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x in (-.31,.31):
        for y in (2.32,2.62):
            for z in (-.6,.6):
                for m in (a,b):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_displaced(part,axis):
    parts = [m for _,m in saddle()]
    seated(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seated(parts)


def test_stock():
    parts = [m for _,m in saddle()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*3.6*1.2-1.2**2+.24**2*.25)


def test_bearings():
    stock = list(bridge())
    for role,m in stock:
        if role!='ray':
            continue
        for y,target,face in [(3,'saddle',1),(8.35,'joist',0)]:
            pts = m.vertices[m.vertices[:,1]==y][:,[0,2]]
            assert len(pts)==4
            assert sum(n.bounds[face,1]==y and (pts>=n.bounds[0,[0,2]]).all() and
                       (pts<=n.bounds[1,[0,2]]).all() for r,n in stock if r==target)==1


def test_river():
    c = Counter(role for role,_ in builder('jinju_deung')())
    assert c['saddle']==c['lock']==c['table']==16 and c['ray']==160
    assert c['ridge']==5 and c['kawara']==15754 and c['cord']==190
