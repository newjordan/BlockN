from collections import Counter
import numpy as np
import pytest
from core.architecture.awa_ren import comb, members, stop
from core.architecture.timber_monuments import builder


def fit(parts):
    for j,m in enumerate(parts[:7],-3):
        r = np.linalg.norm(m.vertices[:,:2],axis=1)
        assert np.count_nonzero(np.isclose(r,.157))==64
        assert np.allclose(m.bounds[:,2],j*.18+np.array([-.085,.085]))
    assert np.allclose(parts[7].bounds,[[-.15,-.15,-.64],[.15,.15,.64]])
    for m,s in zip(parts[8:10],[-1,1]):
        assert np.allclose(m.centroid,[0,0,s*.68])
    cap,post,key = parts[-3:]
    assert np.allclose(cap.bounds,[[-2.64,-1.22,-.62],[-1.86,-.4,.62]])
    assert np.allclose(post.bounds,[[-2.64,-7,-.62],[-1.86,-.59,.62]])
    for m,d in [(cap,.62),(post,.26)]:
        for p in key.vertices:
            z = np.sign(p[2])*d
            y = p[1] if p[1]<-.9 else p[1]+.07*(z-p[2])
            assert np.linalg.norm(m.vertices-[p[0],y,z],axis=1).min()<1e-8
    assert np.allclose(key.bounds[:,2],[-.86,.86])


@pytest.mark.parametrize('part',[*range(10),12,13,14])
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    stock = [m for _,m in comb(.62)]
    fit(stock)
    stock[part].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        fit(stock)


def test_arc_and_draw():
    for a in np.linspace(0,np.pi/2,61):
        parts = [m for _,m in comb(a)]
        fit(parts)
        heel = parts[11]
        assert heel.bounds[0,1]>=-.40000001
        assert heel.bounds[1,0]<parts[10].bounds[0,0]
        for j,m in enumerate(parts[:7]):
            end = parts[10+j%2].vertices[:,:2]
            assert (np.linalg.norm(m.vertices[:,None,:2]-end,axis=2).min(1)<1e-8).sum()==4
    assert sum(m.volume for _,m in stop())==pytest.approx(.78*1.24*6.6+.34*.22*.48)
    parts[-1].vertices[parts[-1].vertices[:,1]>-.9,1]=-.76
    with pytest.raises(AssertionError):
        fit(parts)


def test_arena():
    assert builder('awa_ren') is members
    c = Counter(r for r,m in members())
    assert c['draw']==c['heel']==63 and c['finger']==189 and c['root']==252
    assert c['mat']==1680 and c['dance']==420
    assert c['kawara']>17000
