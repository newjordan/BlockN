from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.miyajima_hibiki import bank, CENTRES
from core.architecture.timber_monuments import builder


def fit(parts):
    def check(role,points):
        v = np.vstack([m.vertices for r,m in parts if r==role])
        assert all(np.any(np.all(np.isclose(v,p),axis=1)) for p in points)
    for x in CENTRES:
        check('clay',[(x,-2.1,0)])
        for z in (-.76,.76):
            for r,ys in [('joist',(-.86,-.46)),('shoe',(-2.28,-2.1))]:
                check(r,product((x-.12,x+.12),ys,(z-.09,z+.09)))
            for y in (-.46,-2.42):
                check('strap',product((x-.055,x+.055),(y,y+.14),(z-.09,z+.09)))
                for u,t in product((x-.055,x+.055),(-.35,.35)):
                    mid = y+.07+.14*t*np.sign(z)
                    check('draw',[(u,mid,z+t),(u,y+.14,z+t)])
                    check('bed',[(u,mid,z+t),(u,y,z+t)])


@pytest.mark.parametrize('role,axis',list(product(('clay','strap','shoe','joist','draw','bed'),range(3))))
def test_displacement(role,axis):
    parts = list(bank(0))
    next(m for r,m in parts if r==role).apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        fit(parts)


def test_suspended_bank():
    parts = list(bank(2))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    # Straps fill both mortises; count the exposed tails and projecting wedges once.
    total = 2*12.6*.4*.4+5*.68*.18*2+10*.24*.18*(2.33-.4-.18)+20*.11*.14*(.7-.18)
    assert sum(m.volume for r,m in parts if r!='clay')==pytest.approx(total)
    assert sorted(m.bounds[1,1] for r,m in parts if r=='clay')==pytest.approx(np.arange(5)*.12-1.02)


def test_basin():
    count = Counter(r for r,_ in builder('miyajima_hibiki')())
    assert count['clay']==count['shoe']==75 and count['strap']==150
    assert count['draw']==count['bed']==300 and count['kawara']>10000
