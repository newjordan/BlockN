from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.sendai_fuki import joint, moving, members, SITES, yaw
from core.architecture.timber_monuments import builder
from scripts import sendai_fuki_plates as plates


def fit(parts,r):
    for i,(m,h) in enumerate(zip(parts,[0,0,-.35,.35],strict=True)):
        np.testing.assert_allclose(m.bounds.mean(0),[0,h,0],atol=1e-8)
        radius = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
        assert (radius.max() if i==1 else radius.min())==pytest.approx(r+.002 if not i else r)
        if not i:
            assert radius.min()*np.cos(np.pi/48)>r
        if i>=2:
            assert radius.max()==pytest.approx(.255)
    for j in range(2):
        assert parts[0].bounds[j,1]==pytest.approx(parts[j+2].bounds[1-j,1])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for _,m in joint()]
    fit(parts,.12)
    parts[part].apply_translation(.025*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('r',[.09,.12,.15])
def test_stock(r):
    parts = [m for _,m in joint(r)]
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    def area(n,a):
        return n*a*a*np.sin(2*np.pi/n)/2
    assert sum(m.volume for m in parts)==pytest.approx(
        .52*(.72**2-area(48,r+.002))+1.28*area(16,r)+.36*(area(48,.255)-area(48,r)))


def test_walks():
    assert builder('sendai_fuki') is members
    c = Counter(r for r,m in members())
    assert (c['bearing'],c['hoop'],c['brace'],c['deck'])==(33,33,60,594)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'test.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==429
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view.get('byteOffset',0)).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    tracks = {}
    time = np.linspace(0,8,193)
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        np.testing.assert_allclose(data(sampler['input'])[:,0],time)
        tracks[ch['target']['node']] = data(sampler['output'])
    moved = set()
    roots = set(doc['scenes'][0]['nodes'])
    for i,p in enumerate(SITES):
        n = anim['channels'][13*i+12]['target']['node']
        assert n in roots and nodes[n]['translation']==list(p)
        q = tracks[n]
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        np.testing.assert_allclose(2*np.arctan2(q[:,1],q[:,3]),yaw(i,time),atol=1e-7)
        children = nodes[n]['children']
        moved.update(children)
        strips = set(children)&tracks.keys()
        assert len(strips)==12
        for child in strips:
            node = nodes[child]
            assert 'matrix' not in node
            prim, = doc['meshes'][node['mesh']]['primitives']
            verts = data(prim['attributes']['POSITION'])
            shapes = np.stack([data(a['POSITION']) for a in prim['targets']])
            assert shapes.shape==(2,52,3) and not shapes[:,:,1:].any()
            delta = tracks[child].reshape(193,2) @ shapes[:,:,0]
            assert not delta[:,:4].any() and np.max(abs(delta[[0,-1]]))<1e-7
            assert np.ptp(delta[:,-1])>.2
            # Inverse initial yaw cancels the baked orientation. Rotation preserves radius.
            u,_,v = node['translation']
            a = yaw(i,0)
            x = verts[:,0]+u*np.cos(a)+v*np.sin(a)
            z = verts[:,2]-u*np.sin(a)+v*np.cos(a)
            assert np.hypot(x+delta,z).max()<1.8
    assert len(moved)==660 and moved.isdisjoint(roots)
