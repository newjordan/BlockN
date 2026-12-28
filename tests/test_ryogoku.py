from collections import Counter
import numpy as np
import pytest
from core.architecture.ryogoku import yoke
from core.architecture.timber_monuments import builder


def fits(parts):
    pin = parts[-1].vertices
    if not np.allclose(pin[:,2].min(),-.66) or not np.allclose(pin[:,2].max(),.66):
        return False
    for m,(a,b) in zip(parts,[(-.18,.18),(-.42,-.18),(.18,.42)]):
        if not np.allclose(m.bounds[:,2],[a,b]):
            return False
        for z in (a,b):
            section = pin[::2]+(pin[1::2]-pin[::2])*(z+.66)/1.32
            if any(np.linalg.norm(m.vertices-p,axis=1).min()>1e-7 for p in section):
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(4))
def test_damage(axis,index):
    parts = [m for _,m in yoke()]
    assert fits(parts)
    parts[index].apply_translation(.025*axis)
    assert not fits(parts)


def test_bores():
    sling,left,right,pin = [m for _,m in yoke()]
    assert all(m.is_volume for m in (sling,left,right,pin))
    def sweep(z):
        return .08*(z-.32*z*z+.32**2*z**3/3)
    assert pin.volume==pytest.approx(sweep(.66)-sweep(-.66))
    for m in (sling,left,right):
        a,b = m.bounds[:,2]
        assert np.prod(m.extents)-m.volume==pytest.approx(sweep(b)-sweep(a))


def test_arena():
    counts = Counter(r for r,m in builder('ryogoku')())
    assert counts['mat']==864 and counts['zabuton']==3456
    assert counts['tread']==384 and counts['tawara']==64
    assert counts['drift']==4 and counts['fork']==8 and counts['kawara']==10752
