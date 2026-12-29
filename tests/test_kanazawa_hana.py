import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kanazawa_hana import collar, members, flowers, ISLANDS
from core.architecture.timber_monuments import builder
from scripts import kanazawa_hana_plates as plates


def fit(parts,w):
    for j,m in enumerate(parts):
        q,peg = divmod(j,2)
        x,z = (.49 if peg else 0),.49
        u,v = (w,w) if peg else (.76,.27)
        for _ in range(q):
            x,z,u,v = -z,x,v,u
        np.testing.assert_allclose(m.bounds,[[x-u,-.3,z-v],[x+u,.41 if peg else .3,z+v]])


@pytest.mark.parametrize('part,axis',list(product(range(8),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in collar()]
    fit(parts,.075)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('w',[.06,.075,.1])
def test_stock(w):
    parts = [m for _,m in collar(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((1.52**2-.44**2)*.6+4*.11*(2*w)**2)
    for rail in parts[::2]:
        assert rail.volume==pytest.approx(.6*(.54*(.44+.54)-(2*w)**2))


def test_bloom(tmp_path,monkeypatch):
    assert builder('kanazawa_hana') is members
    monkeypatch.setattr(plates,'members',flowers)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==511
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    tracks = {}
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,385))
        q = data(s['output'])
        np.testing.assert_allclose(q[0],q[-1],atol=1e-6)
        tracks.setdefault(idx,{})[c['target']['path']] = q
    moved = set()
    for j,(idx,track) in enumerate(tracks.items()):
        bay,i = divmod(j,49)
        node = nodes[idx]
        moved.update(node['children'])
        p = track.get('translation',np.array(node['translation']))
        if not i:
            top = p
            np.testing.assert_allclose([p[:,1].min(),p[:,1].max()],[16,20])
            continue
        q = track['rotation']
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        m = nodes[node['children'][0]]
        vertices = data(doc['meshes'][m['mesh']]['primitives'][0]['attributes']['POSITION'])+m['matrix'][12:15]
        tip = vertices[np.linalg.norm(vertices,axis=1)>(5 if i%2 else 8)].mean(0)
        u = q[:,:3]
        endpt = p+tip+2*np.cross(u,np.cross(u,tip)+q[:,3:]*tip)
        if i%2:
            elbow = endpt
            x,z = ISLANDS[bay]
            assert np.ptp(np.linalg.norm(elbow[:,[0,2]]-[x,z],axis=1)) > 2
            base = p
        else:
            np.testing.assert_allclose(p[:,1],top[:,1]-.39,atol=2e-6)
            np.testing.assert_allclose(p[0,[0,2]],base[[0,2]],atol=2e-6)
            np.testing.assert_allclose(endpt,elbow,atol=6e-6)
    assert moved.isdisjoint(roots) and len(moved)==735
