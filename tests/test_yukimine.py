from collections import Counter
import numpy as np
import pytest
from core.architecture import yukimine as y, timber_monuments


def inspect(parts,z):
    assert set(parts)=={'bed','munagi','peg','west','east'}
    assert all(m.is_volume for m in parts.values())
    peg = parts['peg']
    assert np.allclose(peg.bounds,[[-.84,24.275,z-.075],[.84,24.425,z+.075]])
    for name,a,b,h in [('west',-.65,-.32,.24),('east',.32,.65,.24),('munagi',-.32,.32,1.5)]:
        m = parts[name]
        assert np.allclose(m.bounds,[[a,24,z-h],[b,24.7,z+h]])
        for x in (a,b):
            for _,u,v in peg.vertices:
                assert np.linalg.norm(m.vertices-[x,u,v],axis=1).min()<1e-9
        assert np.isclose(m.volume+(b-a)*peg.volume/1.68,(b-a)*.7*2*h)
    assert np.allclose(parts['bed'].bounds,[[-.72,23.55,z-.24],[.72,24,z+.24]])


@pytest.mark.parametrize('fault',['west','east','munagi','peg','bed','missing','oversize'])
def test_damage(fault):
    parts = dict(y.saddle(3))
    if fault=='missing':
        del parts['peg']
    elif fault=='oversize':
        parts['peg'].apply_scale([1.2,1,1])
    else:
        parts[fault].apply_translation([0,.02,0])
    with pytest.raises(AssertionError):
        inspect(parts,3)


def test_ridge():
    end = -22.5
    for z in y.BENTS:
        parts = dict(y.saddle(z))
        inspect(parts,z)
        assert parts['munagi'].bounds[0,2]==end
        end = parts['munagi'].bounds[1,2]
        for n,m in y.bent(z):
            if n=='blade':
                top = m.vertices[np.isclose(m.vertices[:,1],23.55)]
                assert len(top)==4 and abs(top[:,0]).max()<.72
    assert end==22.5


def test_precinct():
    c = Counter(n for n,m in timber_monuments.builder('yukimine')())
    assert c['munagi']==c['bed']==c['peg']==30 and c['blade']==60
    assert c['hemp']==540 and c['tatami']==448 and c['lamp']==30
    assert c['shed']==13 and c['pier']==26 and c['shield']==40
    assert c['reed']+c['rush']==18360 and sum(c.values())>35000
