import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import nagoya_emaki as parade
from core.architecture.timber_monuments import builder
from scripts import nagoya_emaki_plates as plates


def fit(parts,w):
    for m,(a,b) in zip(parts,[(0,4),(.12,.34),(3.66,3.88),(.34,3.66)],strict=True):
        for corner in product((-w,w),(a,b),(-w,w)):
            assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-8
        v = m.vertices[:,::2]
        square = np.isclose(abs(v).max(1),w)
        assert square.sum()==384
        if m is not parts[0]:
            assert (abs(v).max(1)>=w-1e-9).all()


@pytest.mark.parametrize('n,d',list(product(range(4),range(3))))
def test_damage(n,d):
    parts = [m for _,m in parade.drum()]
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.21)


@pytest.mark.parametrize('w',[.18,.21,.26])
def test_stock(w):
    parts = [m for _,m in parade.drum(w)]
    fit(parts,w)
    assert all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx(4*(4*w*w-96*.126**2*np.sin(np.pi/96)))
    assert np.count_nonzero(np.isclose(np.linalg.norm(parts[1].vertices[:,::2],axis=1),.854))==24*3*2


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
    assert len(anim['channels'])==146*len(parade.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==686*len(parade.SITES)
    groups = iter(tracks.values())
    for site in parade.SITES:
        drums = [next(groups) for _ in range(2)]
        for s,g in zip((-1,1),drums):
            np.testing.assert_allclose(g['origin']-site,[s*parade.H,0,0],atol=1e-6)
        angle = lambda g: 2*np.unwrap(np.arctan2(g['rotation'][:,1],g['rotation'][:,3]))
        drive = angle(drums[0])
        np.testing.assert_allclose(drive,angle(drums[1]))
        assert np.ptp(drive)>9.42
        strips = [next(groups) for _ in range(72)]
        p = np.array([g['translation']-site for g in strips])
        pitch = np.linalg.norm(p-np.roll(p,1,axis=0),axis=2)
        assert pitch.min()>.208 and pitch.max()<.210
        for g,(x,y,z) in zip(strips,p.transpose(0,2,1)):
            dx = x-np.clip(x,-parade.H,parade.H)
            np.testing.assert_allclose(np.hypot(dx,z),.8,atol=5e-6)
            yaw = angle(g)
            np.testing.assert_allclose(-np.sin(yaw)*.8,dx,atol=5e-6)
            np.testing.assert_allclose(-np.cos(yaw)*.8,z,atol=5e-6)
            wrap = abs(dx)>1e-5
            assert np.max(abs(np.sin(12*(yaw-drive))[wrap]),initial=0)<2e-5


def test_export(tmp_path,monkeypatch):
    assert builder('nagoya_emaki') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    monkeypatch.setattr(parade,'SITES',[parade.SITES[6]])
    path = tmp_path/'emaki.glb'
    plates.build(path)
    check(path)
