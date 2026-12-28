import numpy as np
import pytest
from core.architecture.dashi import cart, guide, wheel
from core.architecture.timber_monuments import builder


def test_locking_stations():
    for level in range(4):
        parts = list(guide(level))
        dog = next(m for r,m in parts if r=='dog')
        def locked():
            webs = sorted(m.bounds[:,1].tolist() for r,m in parts if r=='web')
            return (all(np.isclose(m.bounds[1,1],dog.bounds[0,1]) for r,m in parts if r=='guide')
                    and any(np.allclose([a[1],b[0]],dog.bounds[:,1]) for a,b in zip(webs,webs[1:])))
        assert locked()
        dog.apply_translation([0,.1,0])
        assert not locked()
    with pytest.raises(ValueError):
        next(cart(4,'jade'))


def test_wheel_retention():
    parts = list(wheel())
    def retained():
        pegs = [m for r,m in parts if r=='peg']
        a,b = [m.bounds for r,m in parts if r=='prong']
        return (len(pegs)==1 and np.allclose(pegs[0].bounds[:,2],[a[1,2],b[0,2]])
                and np.allclose(pegs[0].bounds[:,0],a[:,0]) and
                np.isclose(a[0,0],max(m.bounds[1,0] for r,m in parts if r=='hub')))
    assert retained()
    peg = parts.pop(-2)
    assert not retained()
    peg[1].apply_translation([0,0,.04])
    parts.append(peg)
    assert not retained()


def test_procession():
    parts = list(builder('dashi')())
    assert sum(r=='peg' for r,m in parts)==12
    assert sum(r=='mask' for r,m in parts)==3
    assert min(m.bounds[0,1] for r,m in parts if r=='iron')==0
    boards = [m for r,m in parts if r=='stage']
    joists = [m for r,m in parts if r=='joist']
    def supported():
        return len(boards)==120 and all(sum(
            np.isclose(j.bounds[1,1],m.bounds[0,1]) and
            m.bounds[0,0]<j.bounds[0,0]<m.bounds[1,0] and
            j.bounds[0,2]<=m.bounds[0,2]<m.bounds[1,2]<=j.bounds[1,2]
            for j in joists)==2 for m in boards)
    assert supported()
    joists[3].apply_translation([0,-.2,0])
    assert not supported()
