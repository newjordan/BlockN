from collections import Counter
import numpy as np
import pytest
from core.architecture.plopis import crown, D
from core.architecture.timber_monuments import builder


def seated(parts):
    for i in range(1,8,2):
        beam = parts[i].vertices
        for j in (i-1,(i-3)%8):
            d = np.linalg.norm(beam[:,None]-parts[j].vertices,axis=2)
            if (d.min(1)<1e-8).sum()!=8:
                return False
    return True


@pytest.mark.parametrize('piece',range(8))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(piece,axis):
    parts = [m for _,m in crown()]
    assert seated(parts)
    parts[piece].apply_translation(.04*axis)
    assert not seated(parts)


def test_octagon():
    for role,m in crown():
        assert m.is_volume
        if role=='socket':
            assert m.volume==pytest.approx(12*.8-2*.8*.6*(.32+.53))
        else:
            # Net bridge plus the two flared tails.
            assert m.volume==pytest.approx(.6*((11.2-D)*.64+2*.8*.85))
            inside = m.vertices[np.max(abs(m.vertices[:,::2]),axis=1)<6]
            assert np.linalg.norm(inside[:,::2].mean(0))==pytest.approx(6)


def test_monastery():
    c = Counter(r for r,_ in builder('plopis')())
    assert c['mast']==5 and c['bronze']==4 and c['rib']==256
    assert c['squinch']==4 and c['tread']==36 and c['king']==39
    assert c['ash']+c['bark']+c['slate']==8*(78*12+4*28*4)+4*3*440+3*108*24
