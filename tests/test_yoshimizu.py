from collections import Counter
import numpy as np
import pytest
from core.architecture.yoshimizu import scarf, stair
from core.architecture.timber_monuments import builder


def profile(m):
    return m.vertices[m.vertices[:,0]>0,1:]


def seated(parts):
    heel,toe,key = parts
    if any(abs(m.bounds[:,0].mean())>1e-8 for m in parts):
        return False
    a,b,c = map(profile,parts)
    def matches(u,v):
        return (np.linalg.norm(u[:,None]-v,axis=2).min(1)<1e-8).sum()
    return matches(a,b)==14 and matches(c,a)==matches(c,b)==3


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    p = [m for _,m in scarf()]
    assert seated(p)
    p[i].apply_translation(.04*axis)
    assert not seated(p)


def test_table_fill():
    parts = [m for _,m in scarf()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume/m.extents[0] for m in parts)==pytest.approx(.84*16)
    # Slice between every consecutive pair of profile breakpoints. Linear
    # edges mean a gap or overlap shows up at one of the two stations.
    profiles = list(map(profile,parts))
    zs = np.unique(np.concatenate(profiles)[:,1].round(8))
    for lo,hi in zip(zs,zs[1:]):
        for z in (lo*.75+hi*.25,lo*.25+hi*.75):
            intervals = []
            for p in profiles:
                ys = sorted(a+(b-a)*(z-u)/(v-u) for (a,u),(b,v) in zip(p,np.roll(p,1,axis=0))
                            if min(u,v)<z<max(u,v))
                intervals.extend(zip(ys[::2],ys[1::2]))
            start,end = np.array(sorted(intervals)).T
            np.testing.assert_allclose(start,[.375*z-1,*end[:-1]],atol=1e-8)
            assert end[-1]==pytest.approx(.375*z-.16)


def test_bearings():
    stairs = list(stair())
    for role,m in stairs:
        v = m.vertices
        h = v[:,1]-.375*v[:,2]
        if role=='tread':
            assert min(h)==pytest.approx(-.16)
        if role in ('heel','toe'):
            np.testing.assert_allclose([min(h),max(h)],[-1,-.16])
        if role=='capbeam':
            np.testing.assert_allclose([min(h),max(h)],[-1.44,-1])
        if role=='pier':
            np.testing.assert_allclose(h[v[:,1]>-6],-1.44)
    np.testing.assert_allclose([m.bounds[1,1] for r,m in stairs if r=='tread'],np.arange(1,33)*.1875)


def test_court():
    c = Counter(r for r,_ in builder('yoshimizu')())
    assert c['heel']==c['toe']==c['drift']==18
    assert c['pier']==48 and c['tread']==192 and c['ridge']==4
    assert c['pile']==280 and c['dais']==16
    assert c['kawara']==22*sum(round(4.5*x) for a in (15,18,21,24) for x in (a+3,9,a,6))
