from collections import Counter
import numpy as np
import pytest
from core.architecture import ryumon as r, timber_monuments


def inspect(p):
    assert set(p)=={'left','right','blade','oakkey'}
    assert all(m.is_volume for m in p.values())
    key = p['oakkey']
    assert np.allclose(key.bounds,[[-1,-.08,-.08],[1,.13,.08]])
    for x,y,d in key.vertices:
        assert np.isclose(y,.08-x/20 if y>0 else -.08)
    for role,a,b in [('left',.32,.76),('blade',-.32,.32),('right',-.76,-.32)]:
        m = p[role]
        for x in (a,b):
            for y in (-.08,.08-x/20):
                for d in (-.08,.08):
                    assert np.linalg.norm(m.vertices-[x,y,d],axis=1).min()<1e-9
        length = 22.8 if role=='blade' else 29.8
        assert np.isclose(m.volume,(b-a)*(1.2*length-.16*(.16-(a+b)/40)))


def joint():
    return {n:m for n,m in r.truss() if n!='web'}


@pytest.mark.parametrize('fault',['left','right','blade','oakkey','missing','reverse','slack'])
def test_damage(fault):
    p = joint()
    if fault=='missing':
        del p['blade']
    elif fault=='reverse':
        p['oakkey'].apply_scale([-1,1,-1])
    elif fault=='slack':
        p['oakkey'].apply_scale([1,1,.95])
    else:
        p[fault].apply_translation([0,.01,0])
    with pytest.raises(AssertionError):
        inspect(p)


def test_bearings():
    p = joint()
    inspect(p)
    assert p['blade'].bounds[1,2]-13==9
    for n,m in r.truss():
        if n=='web':
            x,y,d = m.vertices.T
            assert sum(np.isclose(y,.6))==sum(np.isclose(y,.6-.72*d))==4
            assert np.allclose(abs(x),.32)


def test_precinct():
    c = Counter(n for n,m in timber_monuments.builder('ryumon')())
    assert c['oakkey']==c['blade']==39 and c['web']==195
    assert c['transom']==93 and c['sleeper']==201
    assert c['cushion']==510 and c['igusa']==1020
    assert c['spray']+c['stream']==896 and sum(c.values())>35000
