import numpy as np
import pytest
from core.architecture.ukibutai import guide, ramp, block
from core.architecture.timber_monuments import builder


def test_stop_housing():
    parts = list(guide(-.1))
    def seated():
        jaws = sorted((m.bounds for k,m in parts if k=='jaw'),key=lambda b:b[0,2])
        keys = [m.bounds for k,m in parts if k=='stop']
        return len(keys)==1 and len(jaws)==2 and np.allclose(keys[0],
            [[-.92,jaws[0][0,1],jaws[0][1,2]],[.92,jaws[1][1,1],jaws[1][0,2]]])
    assert seated()
    i = next(i for i,(k,m) in enumerate(parts) if k=='stop')
    parts[i][1].apply_translation([0,0,.03])
    assert not seated()
    parts.pop(i)
    assert not seated()


def test_rolling_contact():
    for h in np.linspace(-1.5,-.1,15):
        parts = list(ramp(h))
        pin = next(m for k,m in parts if k=='pin')
        assert np.allclose(pin.centroid,[0,-.24,-10.3])
        wheels = [m for k,m in parts if k=='roller']
        def rolling():
            return len(wheels)==2 and all(abs(m.bounds[0,1]-h)<.0005 and
                -23<m.centroid[2]<-22.5 and np.isclose(np.linalg.norm(
                    (m.centroid-pin.centroid)[1:]),12.6) for m in wheels)
        assert rolling()
        wheels[0].apply_translation([0,.02,0])
        assert not rolling()
    with pytest.raises(ValueError):
        list(builder('ukibutai')(tide=.8))


def test_sleeve_clearance():
    parts = [(k,m.bounds) for k,m in builder('ukibutai')(tide=-.7)]
    assert len(parts)>10000
    assert sum(k=='pontoon' for k,b in parts)==10
    piles = [b for k,b in parts if k=='guide']
    assert len(piles)==4
    def free():
        return not any(np.all(a<hi) and np.all(b>lo) for k,(a,b) in parts
                       if k not in ('water','guide') for lo,hi in piles)
    assert free()
    parts.append(('jam',block(10,12,-.5,-.2,-25,-23).bounds))
    assert not free()
