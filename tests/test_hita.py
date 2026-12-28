from collections import Counter
import numpy as np
import pytest
from core.architecture.hita import boom
from core.architecture.timber_monuments import builder


def closes(parts):
    # Read the four axes off the exported stock, not the drive angle.
    pins = [parts[i].bounds.mean(0) for i in (4,5,8,9)]
    if not np.allclose(np.subtract(pins[1::2],pins[::2]),[0,.84,0]):
        return False
    for i,j,k,x in [(0,0,2,0),(1,1,3,0),(2,0,1,-.179),(3,0,1,.179),
                    (6,2,3,-.179),(7,2,3,.179)]:
        for p in (pins[j],pins[k]):
            v = parts[i].vertices-p
            hole = v[np.isclose(np.linalg.norm(v[:,1:],axis=1),.064)]
            if len(hole)!=96 or not np.allclose(hole.mean(0),[x,0,0]):
                return False
    return True


@pytest.mark.parametrize('i',range(10))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in boom(.25)]
    assert closes(parts)
    parts[i].apply_translation(.02*d)
    assert not closes(parts)


def test_trim():
    assert .062<.064*np.cos(np.pi/48)
    for a in np.linspace(-.15,.6,76):
        parts = [m for _,m in boom(a)]
        assert closes(parts)
        assert all(m.is_volume for m in parts)
        assert sum(m.euler_number==-2 for m in parts)==6
        assert np.allclose(parts[8].bounds.mean(0),[0,3.6*np.sin(a),3.6*np.cos(a)])
        assert parts[6].bounds[0,1]+2.99-.99>0
    with pytest.raises(ValueError):
        list(boom(.61))


def test_festival():
    c = Counter(r for r,_ in builder('hita')())
    assert c['coal']==12 and c['spar']==24 and c['pin']==48
    assert c['seat']==300 and c['lantern']==120 and c['arm']==270
    assert c['kawara']==15360 and c['rafter']==7680
