from collections import Counter
import numpy as np
import pytest
from core.architecture.iwakura import scarf, swing
from core.architecture.timber_monuments import builder


def fits(parts):
    for key in parts[2:]:
        low,high = key.bounds[:,1]
        if not np.isclose(low,-high):
            return False
        for x,y,z in key.vertices:
            for beam,h in zip(parts[:2],(-.32,.32)):
                slope = .14 if abs(x)>.36 else 0
                if not np.isclose(beam.vertices,[x+slope*(h-y),h,z]).all(1).any():
                    return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for _,m in scarf()]
    assert fits(parts)
    parts[part].apply_translation(.05*axis)
    assert not fits(parts)


def test_sweep():
    for t in np.linspace(-1,1,41):
        frame = list(swing(t))
        nose = frame[0][1].bounds
        assert nose[0,0]==pytest.approx(3-t)
        assert nose[0,1]<4.08<nose[1,1]
        for role,m in frame:
            if role=='sling':
                assert m.volume==pytest.approx(16*np.sin(np.pi/16)*.055**2*6.32)
    with pytest.raises(ValueError):
        list(swing(1.01))


def test_cliff():
    counts = Counter(role for role,m in builder('iwakura')())
    assert counts['bronze']==counts['hammer']==counts['tail']==3
    assert counts['drift']==6 and counts['pile']==105 and counts['tread']==280
    assert counts['kawara']==(72+45)*2*19*3
