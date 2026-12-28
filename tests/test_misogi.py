import numpy as np
import pytest
from core.architecture.misogi import rocker, bearings, cascade
from core.architecture.timber_monuments import builder


def test_axle_keys():
    parts = list(rocker())
    assert all(m.is_volume for _,m in parts)
    def locked():
        for s in (-1,1):
            forks = [m.bounds for r,m in parts if r=='fork' and s*m.centroid[0]>0]
            keys = [m for r,m in parts if r=='tusk' and s*m.centroid[0]>0]
            if len(keys)!=1 or len(forks)!=2:
                return False
            a,b = sorted(forks,key=lambda f:f[0,2])
            lo,hi = keys[0].bounds
            if not np.allclose([lo[0],hi[0],lo[2],hi[2]], [a[0,0],a[1,0],a[1,2],b[0,2]]):
                return False
        return True
    assert locked()
    key = next(p for p in parts if p[0]=='tusk')
    key[1].apply_translation([.08,0,0])
    assert not locked()
    parts.remove(key)
    assert not locked()


def test_bore():
    shells = [m for _,m in bearings()]
    axle = next(rocker())[1]
    def fits():
        return len(shells)==48 and all(np.isclose(np.linalg.norm(m.vertices[:,1:],axis=1).min(),
                                                axle.bounds[1,1]) for m in shells)
    assert fits()
    shells[0].apply_translation([0,.12,0])
    assert not fits()


def test_catch():
    assert sum(1 for _ in builder('misogi')())>10000
    with pytest.raises(ValueError):
        list(cascade(19))
    for angle in (0,6,12,18):
        parts = list(cascade(angle))
        lips = [m for r,m in parts if r=='pour']
        heels = [m for r,m in parts if r=='heel']
        def catches():
            return len(lips)==len(heels)==3 and all(
                h.bounds[1,2]<p.bounds[1,2] and p.bounds[0,1]>h.bounds[1,1]
                for h,p in zip(heels[1:],lips))
        assert catches()
        lips[0].apply_translation([0,0,-1.3])
        assert not catches()
