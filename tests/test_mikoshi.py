from collections import Counter
import pytest
import numpy as np
from core.architecture.mikoshi import litter, rig, members
from core.architecture.timber_monuments import builder


def fits(parts):
    for s in (-1,1):
        bearer = parts[int(s>0)]
        for x,start in [(-.9,2),(.9,5)]:
            pole,key = parts[start],parts[start+1+int(s>0)]
            for y in (-.1,.1):
                for d in (-1,1):
                    for t in (-1,1):
                        lip = [x+.1*d,y,s*1.1+t*.16]
                        bore = [x+d*(.04+.1*y),y,s*1.32+t*.06]
                        if not np.isclose(bearer.vertices,lip).all(1).any():
                            return False
                        if not np.isclose(pole.vertices,bore).all(1).any():
                            return False
                        if not np.isclose(key.vertices,[x+d*(.04+.1*y*2.2),y*2.2,bore[2]]).all(1).any():
                            return False
    return True


@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('direction',np.eye(3))
def test_unseated_litter(index,direction):
    parts = [m for _,m in litter()]
    assert fits(parts) and all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx(.32*(3.04*.4-2*.2**2))
    assert parts[2].volume==pytest.approx(.04*6.9-2*.08*.2*.12)
    parts[index].apply_translation(direction*.07)
    assert not fits(parts)


@pytest.mark.parametrize('h',[1,2.35,3.3])
def test_sling_bearing(h):
    poles = [m.bounds+[0,h,0] for r,m in litter() if r=='pole']
    for r,m in rig(h):
        if r=='sling':
            a,b = m.bounds
            assert any(np.isclose(b[1],p[0,1]) and a[0]<p[0,0]<p[1,0]<b[0]
                       and p[0,2]<a[2]<b[2]<p[1,2] for p in poles)
    with pytest.raises(ValueError):
        next(members(2.31))


def test_treasury():
    c = Counter(r for r,_ in builder('mikoshi')())
    assert c['pole']==c['bearer']==30 and c['lock']==60
    assert c['stand']==28 and c['rope']==8 and c['drum']==c['sling']==4
    assert c['feather']==270 and c['gold']>2000
