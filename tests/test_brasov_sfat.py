from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.brasov_sfat import pendant, half
from core.architecture.timber_monuments import builder


def fit(parts,w):
    for key,post,c in [('inner','drop',-.3),('outer','shaft',.3)]:
        for role,d in [(key,.85),(post,.54),('hammer',.21)]:
            v = parts[role].vertices
            for p in product([c-w,c+w],[-w,w],[-d,d]):
                assert np.linalg.norm(v-p,axis=1).min()<1e-9
    for post in ('shaft','drop'):
        for s,y,z in product([-1,1],[.7,1.1],[-.54,.54]):
            assert np.linalg.norm(parts[post].vertices-[s*(.3-w),s*y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('w',[.07,.105,.15])
def test_scarf(w):
    parts = dict(pendant(w))
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts.values())
    stock = 1.2*6.55*1.08+(5.35-1.2)*.9*.42+8*w*w*(1.7-1.08)
    assert sum(m.volume for m in parts.values())==pytest.approx(stock)


@pytest.mark.parametrize('role,d',list(product(dict(pendant()),range(3))))
def test_damage(role,d):
    parts = dict(pendant())
    parts[role].apply_translation(np.eye(3)[d]*.09)
    with pytest.raises(AssertionError):
        fit(parts,.105)


def test_spring_lines():
    arches = [m.vertices for r,m in half() if r=='arch']
    for i in range(0,24,8):
        for a,b in zip(arches[i:i+7],arches[i+1:i+8]):
            for p in a[a[:,0]==a[:,0].max()]:
                assert np.linalg.norm(b-p,axis=1).min()<1e-9


def test_council():
    c = Counter(r for r,m in builder('brasov_sfat')())
    assert c['drop']==c['inner']==c['outer']==c['hammer']==102
    assert c['seat']==704 and c['purlin']==204 and c['tread']==22


def test_streaming_mirror():
    stream = builder('brasov_sfat')()
    for role,m in stream:
        if role=='rafter':
            expected = m.vertices.copy()*[-1,1,1]
            m.apply_translation(-m.vertices[0].copy())
            other,mirror = next(stream)
            assert other==role
            np.testing.assert_allclose(mirror.vertices,expected)
            return
    pytest.fail('missing rafter')
