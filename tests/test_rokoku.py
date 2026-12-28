from collections import defaultdict
import numpy as np
import pytest
from core.architecture.rokoku import clock, hanger
from core.architecture.timber_monuments import builder


def group(stock):
    parts = defaultdict(list)
    for role,m in stock:
        parts[role].append(m)
    return parts


def test_drive():
    parts = dict(hanger(8))
    def fit():
        if 'wedge' not in parts:
            return False
        lower,upper = (parts[r].vertices for r in ('cotter','wedge'))
        hole = parts['drop'].vertices
        hole = hole[abs(hole[:,0]-8)<.11]
        return (np.allclose(hole.min(0)[:2],lower.min(0)[:2]) and
                np.allclose(hole.max(0)[:2],upper.max(0)[:2]) and
                np.allclose(lower[lower[:,1]>16.41],upper[upper[:,1]<16.59]))
    assert fit()
    wedge = parts.pop('wedge')
    assert not fit()
    parts['wedge'] = wedge.apply_translation([0,0,.15])
    assert not fit()


def test_reading():
    for hour in range(13):
        p = group(clock(hour))
        def aligned():
            return (np.isclose(p['hour'][hour].centroid[1],p['pointer'][0].centroid[1]) and
                    np.isclose(p['water'][-1].bounds[1,1],p['float'][0].bounds[0,1]) and
                    np.isclose(p['float'][0].bounds[1,1],p['staff'][0].bounds[0,1]))
        assert aligned()
        p['staff'][0].apply_translation([0,.1,0])
        assert not aligned()
    with pytest.raises(ValueError):
        list(clock(13))


def test_cascade():
    p = group(builder('rokoku')())
    assert len(p['pan'])==4 and len(p['drop'])==2
    def feeds():
        for jet,flow,water in zip(p['jet'],p['flow'],p['water'][1:4],strict=True):
            a,b = jet.bounds
            c,d = water.bounds
            if not (np.allclose([a[0],b[1]],flow.bounds[1,:2]) and np.isclose(a[1],d[1])
                    and c[0]<a[0]<b[0]<d[0] and c[2]<a[2]<b[2]<d[2]):
                return False
        return len(p['jet'])==3
    assert feeds()
    p['jet'][1].apply_translation([0,0,2])
    assert not feeds()
