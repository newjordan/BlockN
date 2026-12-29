from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kyoto_gion import bridge, loom, members, SIGNS
from core.architecture.timber_monuments import builder


def fit(parts):
    head,left,a,right,b = parts
    for s,jamb,key in [(-1,left,a),(1,right,b)]:
        for y,t in [(6.7,5.664),(7.3,5.736)]:
            for m,w,z in [(head,4.6,.24),(jamb,4.6,.24),(jamb,5.4,.24),
                          (key,5.4,.12),(key,t,.12),(head,t,.12),(head,5.4,.12)]:
                for sign in SIGNS:
                    assert np.linalg.norm(m.vertices-[s*w,y,z*sign],axis=1).min()<1e-8


@pytest.mark.parametrize('i,axis',list(product(range(5),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in bridge()]
    fit(parts)
    parts[i].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in bridge()]
    assert all(m.is_volume for m in parts)
    # Head between posts, full jambs and projecting tenons plus exposed tusks.
    expected = 9.2*1.2*.8+2*(8*.8**2+.6*.6*.48+1.2*.3*.24)
    assert sum(m.volume for m in parts)==pytest.approx(expected)
    v = parts[-1].vertices
    v[v[:,0]>5.5,0] = 5.7
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('pick',range(4))
def test_shed(pick):
    stock = list(loom(pick))
    eyes = [m for k,m in stock if k=='eye']
    warps = [m for k,m in stock if k in ('silk','gold','red')]
    assert len(warps)==2*len(eyes)==82
    for i,m in enumerate(eyes):
        x,h,z = m.centroid
        assert (h>2.51)==((i+pick)%4<2)
        for s,w in zip(SIGNS,warps[2*i:2*i+2]):
            v = w.vertices
            assert np.allclose(v[v[:,2]==4*s].mean(0),[x,2.51,4*s])
            assert np.allclose(v[v[:,2]==0].mean(0),m.centroid)
            assert abs(v[v[:,2]==0,0]-x).max()<.045
            assert abs(v[v[:,2]==0,1]-h).max()+.65*.05/4<.065


def test_precinct():
    assert builder('kyoto_gion') is members
    c = Counter(k for k,_ in members())
    assert c['ridge']==5 and c['head']==20 and c['kusabi']==40
    assert c['eye']==820 and c['pillar']==480 and c['board']==1000
