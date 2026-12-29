import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import himeji_sensu as fan
from core.architecture.timber_monuments import builder
from scripts import himeji_sensu_plates as plates


def joint(r):
    return [m for _,m in fan.comb(r)]+[fan.cheek(True,.24*i,r) for i in fan.LEAVES]


def fit(parts,r):
    np.testing.assert_allclose(parts[0].bounds,[[-.45,-2,-1.75],[.45,-1.5,1.75]])
    for m,z in zip(parts[15:18],[0,-1.69,1.69]):
        np.testing.assert_allclose(m.bounds.mean(0),[0,0,z],atol=1e-9)
        np.testing.assert_allclose(np.sort(np.hypot(*m.vertices.T[:2]))[2:96],r)
    teeth,arms = parts[1:15],parts[18:]
    stack = teeth[:1]
    stack += [m for pair in zip(arms,teeth[1:]) for m in pair]
    for i,m in enumerate(stack):
        x,y,z = m.vertices.T
        np.testing.assert_allclose(abs(z-.12*(i-13)),.05)
        np.testing.assert_allclose(np.sort(np.hypot(x,y))[:64],r+.005)
        assert (y.max() if i%2 else y.min())==pytest.approx(3 if i%2 else -1.5)


@pytest.mark.parametrize('i,d',list(product(range(31),range(3))))
def test_shift(i,d):
    parts = joint(.17)
    parts[i].apply_translation(np.eye(3)[d]*.025)
    with pytest.raises(AssertionError):
        fit(parts,.17)


@pytest.mark.parametrize('r',[.14,.17,.20])
def test_stock(r):
    parts = joint(r)
    fit(parts,r)
    assert all(m.is_volume for m in parts)
    hole = 16*(r+.005)**2*np.sin(np.pi/16)
    assert (r+.005)*np.cos(np.pi/32)>r
    for i,h in [(1,1.82),(18,3.32)]:
        assert parts[i].volume==pytest.approx(.1*(.64*h-hole))
    assert .32*np.sqrt(2)<1.5  # shank heel swept above sill


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    assert len(anim['channels'])==12*len(fan.SITES)
    for c,(j,i) in zip(anim['channels'],product(range(len(fan.SITES)),filter(bool,fan.LEAVES))):
        idx = c['target']['node']
        assert idx in roots and c['target']['path']=='rotation'
        node = doc['nodes'][idx]
        np.testing.assert_allclose(node['translation'],fan.SITES[j])
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        t = np.arange(601)/60
        np.testing.assert_allclose(data(sampler['input']).ravel(),t)
        q = data(sampler['output'])
        np.testing.assert_allclose(q[[0,-1]], [node['rotation']]*2,atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
        x,y,z,w = q.T
        assert not x.any() and not y.any()
        a = i*np.pi/15*(.61+.39*np.cos(np.pi*t/5+(j-2)*1.2))
        np.testing.assert_allclose(2*np.arctan2(z,w)+a[0],a,atol=3e-7)
    assert moved.isdisjoint(roots) and len(moved)==len(fan.SITES)*12*169


def test_export(tmp_path,monkeypatch):
    assert builder('himeji_sensu') is fan.members
    assert len(fan.SITES)==11
    monkeypatch.setattr(fan,'SITES',fan.SITES[:1])
    monkeypatch.setattr(plates,'SITES',fan.SITES)
    monkeypatch.setattr(plates,'members',fan.moving)
    path = tmp_path/'screen.glb'
    plates.build(path)
    check(path)
