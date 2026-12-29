from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.iza_skit import crib, members


def fit(parts):
    # Recover each corner from the two independently cut beds and the pin.
    for s,t in product((-1,1),repeat=2):
        def points(role):
            x,y,z = np.vstack([m.vertices for r,m in parts if r==role]).T
            return np.round(np.column_stack((s*x-6,y,t*z-16)),8)
        for role in ('cheek','saddle'):
            v = points(role)
            bed = v[(v[:,1]>0)&(v[:,1]<.4)&(abs(v[:,0])<=.25)&(abs(v[:,2])<=.25)]
            for x,z in product((-.25,-.06,.06,.25),repeat=2):
                assert np.any(np.all(np.isclose(bed,[x,.2+.16*x+.12*z,z]),axis=1))
        pin = points('pin')
        for p in product((-.06,.06),(0,.4),(-.06,.06)):
            assert np.any(np.all(np.isclose(pin,p),axis=1))


@pytest.mark.parametrize('role,axis',list(product(('cheek','saddle','pin'),range(3))))
def test_slipped_corner(role,axis):
    parts = list(crib(True))
    next(m for r,m in parts if r==role).apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('door',[False,True])
def test_course(door):
    parts = list(crib(door))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    # Subtract four duplicate crossings and the optional entrance.
    assert sum(m.volume for _,m in parts)==pytest.approx((2*(33.5+13.5)-3.2*door)*.2-4*.1)


def test_precinct():
    counts = Counter(r for r,_ in members())
    assert counts['pin']==400 and counts['mast']==4 and counts['king']==85
    assert counts['hip']==36 and counts['cross']==18 and counts['slate']>20000
