import numpy as np
import pytest
from core.architecture.toshiya import rack, target
from core.architecture.timber_monuments import builder


def test_comb():
    parts = list(rack())
    def fitted():
        lands = [m.bounds for r,m in parts if r=='land']
        teeth = [m.bounds for r,m in parts if r=='finger']
        heels = [m.bounds for r,m in parts if r=='heel']
        return len(teeth)==9 and len(heels)==18 and all(
            np.allclose(t[:,0],[a[1,0],b[0,0]]) and
            np.allclose(a[:,2],[c[1,2],d[0,2]]) and
            np.allclose([c[1,1],d[1,1],a[0,1]],t[0,1])
            for t,a,b,c,d in zip(teeth,lands,lands[1:],heels[::2],heels[1::2]))
    assert fitted()
    heel = next(p for p in parts if p[0]=='heel')
    parts.remove(heel)
    assert not fitted()
    heel[1].apply_translation([0,0,.04])
    parts.insert(0,heel)
    assert not fitted()


def test_travel():
    for h in (0,1.5,3):
        parts = list(target(h))
        slider = next(m for r,m in parts if r=='slider')
        lips = [m.bounds for r,m in parts if r=='lip']
        def guided():
            a,b = slider.bounds
            return all(np.allclose([a[0],b[0]],[l[1,0],r[0,0]]) and
                       l[0,1]<=a[1]<b[1]<=l[1,1] and a[2]<=l[0,2]<l[1,2]<=b[2]
                       for l,r in zip(lips[::2],lips[1::2]))
        assert guided()
        slider.apply_translation([.1,0,0])
        assert not guided()
    with pytest.raises(ValueError):
        list(target(3.1))


def test_range():
    parts = list(builder('toshiya')())
    assert sum(r=='string' for r,m in parts)==240
    assert sum(r=='spire' for r,m in parts)==2
    bull = next(m for r,m in parts if r=='bull' and m.centroid[0]>0)
    def clear():
        y,z = bull.centroid[1:]
        return all(b[0]<=-60 or a[0]>=60 or not (a[1]<y<b[1] and a[2]<z<b[2])
                   for _,m in parts for a,b in [m.bounds])
    assert clear()
    parts.append(('damage',bull.copy().apply_translation([-63,0,0])))
    assert not clear()
