from collections import Counter
import numpy as np
import pytest
from core.architecture.kallavesi_risti import valley
from core.architecture.timber_monuments import builder


def fit(parts):
    post,beam,a,b,c,d = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    assert len(post & beam)==16
    for outer,inner in ((a,b),(d,c)):
        assert len(inner & outer)==12
        assert len(inner & post)==8
        assert len(inner & beam)==len(outer & beam)==4


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(6))
def test_damage(axis,piece):
    parts = list(valley())
    fit(parts)
    parts[piece][1].apply_translation(.08*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('taper',[.08,.15,.21])
def test_stock(taper):
    parts = list(valley(taper))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    # Gross post and rake less shared pocket plus projecting wedge stock.
    assert sum(m.volume for _,m in parts)==pytest.approx(
        (23.6-6.5-11)*1.2+6*1.2*.54+2*.5*.6*(1.74-.54))


def test_crossing():
    c = Counter()
    seams = Counter()
    for role,m in builder('kallavesi_risti')():
        c[role]+=1
        if role in ('pitch','tar','slate') and m.bounds[1,1]<25:
            for x,y,z in m.vertices.round(6):
                if abs(x)==abs(z) and abs(x)>=3:
                    seams[x,y,z]+=1
    assert len(seams)==4*17*2 and set(seams.values())=={2,4}
    assert c['strut']==c['raker']==c['tower']==4
    assert c['birch']==c['ash']==8 and c['seat']==176
    assert sum(c[r] for r in ('pitch','tar','slate'))==8*(22*62+46*18)
