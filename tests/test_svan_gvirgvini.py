from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.svan_gvirgvini import T, RADII, ring, hall
from core.architecture.timber_monuments import builder


def fit(parts):
    # Each drift pierces two socket cheeks and the adjacent mitred tongue.
    for i in range(0,16,4):
        socket = parts[i+1]
        for key in parts[i+2:i+4]:
            for p in key.vertices:
                assert np.linalg.norm(socket.vertices-p,axis=1).min()<1e-8
            tongues = [parts[i],parts[(i+4)%16]]
            for p in key.vertices[:]:
                for y in (.24,.54):
                    target = [p[0],y,p[2]]
                    for pair in ([socket],tongues):
                        assert min(np.linalg.norm(m.vertices-target,axis=1).min() for m in pair)<1e-8


@pytest.mark.parametrize('w',[.05,.09,.13])
def test_stock(w):
    for r in RADII:
        parts = [m for _,m in ring(r,w)]
        fit(parts)
        assert all(m.is_volume and m.body_count==1 for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(8*T*((r+.6)**2-(r-.6)**2)*.78)


@pytest.mark.parametrize('i,k',list(product(range(16),range(3))))
def test_damage(i,k):
    parts = [m for _,m in ring(4)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts)


def test_bearings():
    stock = list(hall())
    rails = [m for r,m in stock if r=='tongue'][::4]
    beds = np.array([m.bounds for m in rails])
    for m,b in zip(rails,beds):
        b[0,2] = m.vertices[m.vertices[:,1]==b[0,1],2].min()
    np.testing.assert_allclose(beds[:-1,1,1],beds[1:,0,1])
    np.testing.assert_allclose(beds[1:,1,2]-beds[:-1,0,2],.65)
    for role,m in stock:
        if role=='post':
            assert m.bounds[1,1]==beds[0,0,1]


def test_precinct():
    c = Counter(r for r,m in builder('svan_gvirgvini')())
    assert c['tongue']==c['socket']==420 and c['drift']==840
    assert c['post']==112 and c['snow']+c['slate']==20160
