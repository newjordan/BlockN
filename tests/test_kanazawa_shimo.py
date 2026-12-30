import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import kanazawa_shimo as garden
from core.architecture.timber_monuments import builder
from scripts import kanazawa_shimo_plates as plates


def joint(r):
    return [m for role,m in [*garden.head(r),*garden.winch(r)]
            if role in ('bearing','shaft','rim','stop','drum')]


def fit(parts,r):
    seats = [(s*.81,.12,r+.004) for s in (-1,1)]+[(0,1.18,r)]
    for s in (-1,1):
        seats.extend([(s*.45,.14,r),(s*.45-.18,.04,r),(s*.45+.18,.04,r),(s*1.04,.08,r)])
    assert len(parts)==len(seats)
    for m,(z,h,bore) in zip(parts,seats):
        for dx,dz in product([-bore,bore],[-h,h]):
            assert np.linalg.norm(m.vertices-[dx,0,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(11),range(3))))
def test_damage(n,d):
    parts = joint(.115)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.115)


@pytest.mark.parametrize('r',[.1,.115,.13])
def test_stock(r):
    parts = joint(r)
    fit(parts,r)
    assert r<(r+.004)*np.cos(np.pi/48)
    assert all(m.is_volume for m in parts)
    rings = parts[:2]+parts[3:]
    assert all(m.euler_number==0 for m in rings)
    layers = sorted((m.bounds[0,2],m.bounds[1,2]) for m in rings)
    assert all(a[1]<=b[0]+1e-9 for a,b in zip(layers,layers[1:]))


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
    assert len(anim['channels'])==111*18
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
    assert moved.isdisjoint(roots) and len(moved)==93*18
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for X,Z in garden.GROVE:
        drum,crown,falls = next(groups),next(groups),next(groups)
        _,_,s,c = drum['rotation'].T
        h = crown['translation'][:,1]
        assert np.ptp(h)>.643
        np.testing.assert_allclose(h,18-.56*np.arctan2(s,c),atol=2e-6,rtol=0)
        np.testing.assert_allclose(h+falls['scale'][:,1],20.9,atol=2e-6,rtol=0)
        for i in range(36):
            a,b = next(groups),next(groups)
            d = np.array([np.sin(i*np.pi/18),0,np.cos(i*np.pi/18)])
            np.testing.assert_allclose(a['origin'],[X,5,Z]+6*d,atol=1e-6)
            elbow = a['origin']+garden.SPAN*radial(a)
            np.testing.assert_allclose(b['translation'],elbow,atol=6e-6,rtol=0)
            tip = b['translation']+garden.SPAN*radial(b)
            np.testing.assert_allclose(tip,crown['translation']+.7*d,atol=6e-6,rtol=0)


def test_export(tmp_path,monkeypatch):
    assert builder('kanazawa_shimo') is garden.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'shimo.glb'
    plates.build(path)
    check(path)
