import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import osaka_seri as parade
from core.architecture.timber_monuments import builder
from scripts import osaka_seri_plates as plates


def fit(parts,depth):
    for i,m in enumerate(parts):
        hand = (-1,1)[i//2]
        nut = i%2
        x,y,z = m.vertices.T
        r = np.hypot(x,z)
        mask = (r>.1)&(r<.4)
        assert mask.sum()==32*(33 if nut else 113)
        phase = y*2*np.pi/.48-hand*np.arctan2(-z,x)
        np.testing.assert_allclose(r[mask],.24+.009*nut+depth*np.cos(phase[mask]),atol=1e-10)
        assert [y.min(),y.max()]==pytest.approx([1.68,2.64] if nut else [.12,3.48])


def pair(depth):
    return [parade.thread(h,n,depth) for h,n in product((-1,1),(False,True))]


@pytest.mark.parametrize('n,d',list(product(range(4),range(3))))
def test_damage(n,d):
    parts = pair(.046)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.046)


@pytest.mark.parametrize('depth',[.03,.046,.055])
def test_stock(depth):
    parts = pair(depth)
    fit(parts,depth)
    assert all(m.is_volume and m.body_count==1 for m in parts)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    tracks = {}
    moved = set()
    roots = doc['scenes'][0]['nodes']
    assert len(anim['channels'])==7*len(parade.SITES)
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        key = c['target']['path']
        a = data(sampler['output']).astype(float)
        np.testing.assert_allclose(a[[0,-1]],[node[key]]*2,atol=2e-6)
        tracks.setdefault(idx,dict(origin=np.array(node['translation'])))[key] = a
    assert moved.isdisjoint(roots) and len(moved)==58*len(parade.SITES)
    groups = iter(tracks.values())
    def angle(g):
        q = g['rotation']
        return 2*np.unwrap(np.arctan2(q[:,1],q[:,3]))
    for x,z in parade.SITES:
        left,right,beam,disk = [next(groups) for _ in range(4)]
        p = beam['translation']
        h = p[:,1]
        assert np.ptp(h)>1.439 and h.min()>=0 and h.max()<1.441
        assert (.12+h<1.68).all() and (3.48+h>2.64).all()
        np.testing.assert_allclose(p[:,0],x)
        np.testing.assert_allclose(p[:,2],z)
        np.testing.assert_allclose(disk['translation'],p)
        np.testing.assert_allclose(angle(disk),np.sign(x)*np.pi*h/1.44,atol=1e-6)
        for s,g in zip((-1,1),(left,right)):
            np.testing.assert_allclose(g['translation'],p+[s*1.65,0,0])
            np.testing.assert_allclose(np.exp(1j*(angle(g)-s*2*np.pi*h/.48)),1,atol=2e-6)


def test_export(tmp_path,monkeypatch):
    assert builder('osaka_seri') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    monkeypatch.setattr(parade,'SITES',parade.SITES[:2])
    path = tmp_path/'seri.glb'
    plates.build(path)
    check(path)
