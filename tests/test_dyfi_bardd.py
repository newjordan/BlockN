from collections import Counter
import numpy as np
import pytest
from core.architecture.dyfi_bardd import yoke, F
from core.architecture.timber_monuments import builder


def fit(parts):
    points = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    for i in (1,4):
        assert len(points[0]&points[i])==48
        for k in (i+1,i+2):
            assert len(points[i]&points[k])==16
            assert len(points[0]&points[k])==8
    assert len(points[1]&points[4])==4


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(7))
def test_damage(axis,piece):
    parts = list(yoke())
    fit(parts)
    parts[piece][1].apply_translation(.08*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('draft',[.03,.06,.11])
def test_stock(draft):
    parts = list(yoke(draft))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(
        2*29*1.4*1.36+(18-2*1.4)*1.2*.56+4*.29*.4*(2-1.36))


def test_horseshoe():
    c = Counter()
    edges = Counter()
    for role,m in builder('dyfi_bardd')():
        c[role]+=1
        if role in ('slate','blue','kawara','gold') and m.bounds[0,1]>14 and np.linalg.norm(m.centroid[[0,2]])>12:
            for p in m.vertices.round(6):
                if abs(np.hypot(p[0],p[2])/(1+F**2)**.5-round(np.hypot(p[0],p[2])/(1+F**2)**.5))<1e-6:
                    edges[tuple(p)]+=1
    assert c['collar']==31 and c['elm']==c['ash']==c['blade']==62
    assert c['seat']==24*22*6
    assert len(edges)==32*31*2
    assert Counter(edges.values())=={1:8,2:236,4:1740}
