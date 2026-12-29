import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.nagasaki_musubi import saddle, members, parade, route, L
from core.architecture.timber_monuments import builder
from scripts import nagasaki_musubi_plates as plates


def fit(parts,t):
    cap,left,key,right,pin = parts
    for a,f,k in [(-3,left,key),(3,right,pin)]:
        for m,widths in [(cap,[.32]),(f,[.32,.58]),(k,[.85])]:
            for w in widths:
                for z in (-w,w):
                    for x in (a-.1,a+.1):
                        for y in (-1.48,-1.26+t*z):
                            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in saddle(10)]
    fit(parts,.06)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('t',[.03,.06,.09])
def test_stock(t):
    parts = [m for r,m in saddle(10,t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 8*.64*.85+2*(1.2*(8.2*1.16+.85*.52)+.54*.2*.22)
    assert sum(m.volume for m in parts)==pytest.approx(stock)


def test_knot():
    assert builder('nagasaki_musubi') is members
    counts = Counter()
    for r,m in members():
        counts[r]+=1
        if r=='plank':
            if counts[r]==1:
                first = m.vertices
            else:
                assert len(set(map(tuple,last)) & set(map(tuple,m.vertices)))==4
            last = m.vertices
    assert np.sum(np.linalg.norm(last[:,None]-first,axis=-1)<1e-8)==4
    assert [counts[k] for k in ('fork','kusabi','plank','arch','wand','horn','tread')]==[90,90,1152,48,50,4,150]
    np.testing.assert_allclose(route([0,L/2])[0],[[0,15,0],[0,5,0]],atol=1e-9)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',parade)
    path = tmp_path/'test.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==100
    def data(ch):
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1441,-1)
    moved = set()
    for i in range(50):
        shift,turn = anim['channels'][2*i:2*i+2]
        node = shift['target']['node']
        assert node==turn['target']['node']
        moved.update(doc['nodes'][node]['children'])
        p,q = data(shift),data(turn)
        np.testing.assert_allclose(p[0],p[-1],atol=1e-6)
        np.testing.assert_allclose(q[[0,-1]],[[0,0,0,1]]*2,atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        delta = np.diff(p[:,[0,2]],axis=0)
        np.testing.assert_allclose(np.linalg.norm(delta,axis=1),L/1440,atol=2e-5)
        yaw = np.unwrap(np.arctan2(*delta.T))
        rotation = np.unwrap(2*np.arctan2(q[:,1],q[:,3]))
        mid = (rotation[1:]+rotation[:-1])/2
        np.testing.assert_allclose(yaw-yaw[0],mid-mid[0],atol=.001)
    assert len(moved)==50*11+2*(2+2*5)
