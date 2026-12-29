from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kartli_deda import saddle, course
from core.architecture.timber_monuments import builder


def fit(parts):
    mother,lower,upper,pin = parts
    for x,z in product((-.21,.21),repeat=2):
        for m in (mother,lower,upper):
            assert np.linalg.norm(m.vertices-[x,6.6,z],axis=1).min()<1e-8
    for x,y,z in product((-1,.5),(6.8,7),(-.1,.1)):
        for m in (pin,lower if x<0 else upper):
            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('idx,axis',list(product(range(4),range(3))))
def test_damage(idx,axis):
    parts = [m for _,m in saddle()]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_joint():
    parts = [m for _,m in saddle()]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(6+17*1.2)


def test_twisted_bearings():
    previous = None
    for n in range(17):
        _,m = next(course(n))
        if previous:
            assert previous.bounds[1,1]==pytest.approx(m.bounds[0,1])
            # Map a bearing strip into the lower rail's local frame.
            a = np.radians(9*(n-1))
            rot = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            bed = previous.vertices[:,[0,2]] @ rot
            top = m.vertices[:,[0,2]] @ rot
            outer = top[top[:,1].argsort()[-2]]
            center = top.mean(axis=0)
            assert bed[:,1].min()<center[1]<bed[:,1].max()
            assert abs(center[0])<center[1]
            assert outer[1]>bed[:,1].min()
        previous = m


def test_court():
    counts = Counter(r for r,m in builder('kartli_deda')())
    assert counts['mother']==counts['pin']==28
    assert counts['crib']==476
    assert sum(counts[r] for r in ('lapis','clay','ochre'))-28==22848  # exclude door lintels
