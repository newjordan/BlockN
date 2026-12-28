import numpy as np
import pytest
from core.architecture import hinomi as h
from core.architecture.timber_monuments import builder


def test_bonnet_retention():
    parts = list(h.bed())
    horns = [m for r,m in parts if r=='horn']
    keys = [m for r,m in parts if r=='lock']
    assert len(horns)==4 and all(m.is_volume and m.euler_number==0 for m in horns)
    def retained():
        for m in horns:
            bore = m.vertices[np.isclose(abs(m.vertices[:,1]-.73),.08)]
            assert len(bore)==8
            if not any(np.allclose(k.bounds[:,1:], [bore.min(0)[1:],bore.max(0)[1:]])
                       and k.bounds[0,0]<m.bounds[0,0] and k.bounds[1,0]>m.bounds[1,0]
                       for k in keys):
                return False
        return True
    assert retained()
    keys[0].apply_translation([.25,0,0])
    assert not retained()
    keys.pop(0)
    assert not retained()


def test_balance():
    for angle in [-60,-36,0,18,60]:
        stock = list(h.signal(angle))[len(list(h.bed())):]
        def balanced():
            return np.linalg.norm(sum(m.volume*m.center_mass[:2]*(4 if r=='ballast' else 1)
                                      for r,m in stock)) < 1e-8
        assert balanced()
        stock[-1][1].apply_translation([.1,0,0])
        assert not balanced()
    with pytest.raises(ValueError):
        list(h.signal(61))


def test_patrol():
    parts = [(r,m.bounds.copy()) for r,m in builder('hinomi')()]
    assert sum(r=='pin' for r,b in parts)==2
    def clear():
        return not any(np.all(b[1]>lo) and np.all(b[0]<hi) for _,b in parts for lo,hi in
                       [([10,7.001,-.6],[41,9,.6]),([-.6,7.001,8],[.6,9,37])])
    assert clear()
    next(b for r,b in parts if r=='board' and b[0,0]==10.2 and abs(b[0,2])<.4)[:,1] += .2
    assert not clear()
