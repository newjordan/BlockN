from collections import Counter
import numpy as np
import pytest
from core.architecture import chaichi, timber_monuments


def check(parts):
    beam,shaft,*rest = parts
    assert all(m.is_volume for m in parts)
    assert np.isclose(shaft.volume,.32**2*3.12-2*.16**2*.32)
    for x in (-.16,.16):
        for y in (-.16,.16):
            for z in (-.32,.32):
                assert np.linalg.norm(beam.vertices-[x,y,z],axis=1).min()<1e-8
    for s,start in [(-1,0),(1,26)]:
        key,*ring,post = rest[start:start+26]
        for x,y,z in key.vertices:
            assert np.linalg.norm(shaft.vertices-[np.sign(x)*.16,y,z],axis=1).min()<1e-8
        assert np.allclose(post.bounds,[[-.38,-5,s*.77-.38],[.38,-.46,s*.77+.38]])
        for m in ring:
            assert np.allclose(m.bounds[:,2],[s*.77-.45,s*.77+.45])
            v = m.vertices[:,:2]
            assert np.count_nonzero(np.isclose(np.linalg.norm(v,axis=1),.46))==4
            assert np.count_nonzero(np.isclose(abs(v).max(1),.16))==4


@pytest.mark.parametrize('i',[0,1,2,7,27,28,45,53])
def test_damage(i):
    parts = [m for _,m in chaichi.fulcrum()]
    check(parts)
    parts[i].apply_translation([.03,.01,0])
    with pytest.raises(AssertionError):
        check(parts)


@pytest.mark.parametrize('n',range(21))
def test_index(n):
    parts = list(chaichi.scale(n))
    d = dict(parts)
    mark = [m for r,m in parts if r=='graduation'][n]
    x = mark.centroid[0]
    assert np.isclose(x,3+n*.25)
    assert np.isclose(d['poise'].centroid[0],x)
    assert np.isclose(d['poise'].bounds[1,1],d['shoe'].bounds[0,1])
    for a in (x-.22,x+.22):
        for b in (-.48,mark.bounds[1,1]):
            for c in (-.32,.32):
                assert np.linalg.norm(d['shoe'].vertices-[a,b,c],axis=1).min()<1e-8
    assert np.isclose(d['tray'].centroid[0],-2)


def test_exchange():
    c = Counter(r for r,m in timber_monuments.builder('chaichi')())
    assert c['journal']==96 and c['lock']==4 and c['lot']==12
    assert c['chest']==324 and c['tea']==216 and c['counter']==54 and c['tread']==80
    assert sum(c.values())>30000
