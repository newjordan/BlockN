from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.thimphu_cham import members, outrigger
from core.architecture.timber_monuments import builder


def fit(pair):
    for mesh in pair:
        for z,ys in [(0,(-.38,0)),(.42,(-.65,-.38,0)),(.96,(-.65,0))]:
            for sign,y in product((-1,1),ys):
                target = [sign*(.19+.15*z),y,z]
                assert np.linalg.norm(mesh.vertices-target,axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(2),range(3))))
def test_shift(part,axis):
    pair = [m for _,m in outrigger()]
    fit(pair)
    pair[part].apply_translation(.08*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(pair)


def test_heel():
    header,arm = [m for _,m in outrigger()]
    assert header.volume+arm.volume==pytest.approx(2*.9*1.2+3*.78*.65)
    assert arm.volume==pytest.approx(3*.78*.65+.42*.38*(.38+.506)/2+.54*.65*(.506+.668)/2)
    v = arm.vertices
    v[v[:,2]>.9,0] *= .19/.334
    with pytest.raises(AssertionError):
        fit((header,arm))


def test_courts():
    assert builder('thimphu_cham') is members
    c = Counter()
    for r,m in members():
        c[r] += 1
        if r=='header':
            seat = m.bounds[1,1]
        if r=='arm':
            assert m.bounds[1,1]==pytest.approx(seat)
    assert c['header']==c['arm']==936
    assert c['mask']==80 and c['king']==220 and c['kawara']==21120
