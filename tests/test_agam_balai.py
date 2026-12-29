from collections import Counter
import numpy as np
import pytest
from core.architecture.agam_balai import trestle, ridge
from core.architecture.timber_monuments import builder


def fit(parts):
    head,left,p,right,q = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    for leg,pin in [(left,p),(right,q)]:
        assert len(head & leg)==32
        assert len(head & pin)==16
        assert len(leg & pin)==8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(5))
def test_displaced(axis,piece):
    parts = list(trestle(5))
    fit(parts)
    parts[piece][1].apply_translation(np.eye(3)[axis]*.06)
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('x',[2,6,10,14])
def test_volume(x):
    drop = max(16,ridge(x)-7)-11.5
    parts = list(trestle(drop))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(
        2.9*.72+2*(drop*.68*.62+.28*.46*.4+.58*.18**2))


def test_green():
    c = Counter(r for r,_ in builder('agam_balai')())
    assert c['head']==56 and c['peg']==c['leg']==112
    assert c['horn']==14 and c['tread']==140
    assert c['ijuk']+c['fibre']+c['slate']==28672
