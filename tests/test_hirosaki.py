from collections import Counter
import numpy as np
import pytest
from core.architecture.hirosaki import collar, sweep
from core.architecture.timber_monuments import builder


def seated(parts):
    stem,*rest = parts
    origin = stem.bounds.mean(0)
    for s,jaw,key in [(-1,*rest[:2]),(1,*rest[2:])]:
        if not np.allclose(jaw.bounds.mean(0)-origin,[.07,0,s*.27]):
            return False
        if not np.allclose(key.bounds.mean(0)-origin,[s*.12,0,0]):
            return False
        for m in (stem,*rest[::2]):
            x,y,z = (m.vertices-origin).T
            hole = (abs(x-s*.12)<.061)&(abs(y)<.2)
            if not hole.any() or not np.allclose(abs(y[hole]),.09*(1+.52*s*z[hole])):
                return False
    return True


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in collar()]
    assert seated(parts)
    parts[i].apply_translation(.02*d)
    assert not seated(parts)


def test_ring():
    parts = [m for _,m in collar()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.14*1.08*.64+.48**2*.96+2*.12*.18*.34)
    for s,key in zip((-1,1),parts[2::2]):
        for travel in np.linspace(0,1.25,51):
            v = key.vertices+[0,0,s*travel]
            for z in np.linspace(-.54,.54,37):
                heights = np.interp(z,[v[:,2].min(),v[:,2].max()],
                                    [abs(v[v[:,2]==end,1]).max() for end in (v[:,2].min(),v[:,2].max())])
                if v[:,2].min()<=z<=v[:,2].max():
                    assert heights<=.09*(1+.52*s*z)+1e-10


def test_seams():
    for i in range(384):
        a,b = [sweep(j,4.9,7.6,-.14,0) for j in (i,i+1)]
        assert a.is_volume
        assert np.allclose(a.vertices[::2],b.vertices[1::2])
        assert np.allclose(sweep(i+96,4.9,7.6,-.14,0).vertices-a.vertices,[0,4.8,0])


def test_garden():
    counts = Counter(r for r,_ in builder('hirosaki')())
    assert counts['jaw']==counts['kusabi']==246
    assert counts['stringer']==1920 and counts['light']==260
    assert counts['snow']+counts['kawara']==3*4*58*10+65*7
