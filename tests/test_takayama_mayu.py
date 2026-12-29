import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import takayama_mayu as parade
from core.architecture.timber_monuments import builder
from scripts import takayama_mayu_plates as plates


def stack(gap):
    return [m for role,m in parade.barrel(gap) if role in ('cheek','bank','heart')]+[m for _,m in parade.guide(gap)][:2]


def fit(parts,gap):
    root,left,right,shoe,slide = parts
    for m in parts:
        assert m.is_volume
    np.testing.assert_allclose(root.extents,[1.78,1.78,3.88])
    np.testing.assert_allclose(root.bounds.mean(0),0,atol=1e-9)
    for sign,m in [(-1,left),(1,right)]:
        x,y,z = m.vertices.T
        edge = abs(z)<1.9
        assert edge.sum()==384
        np.testing.assert_allclose(z[edge],(1.24*x/np.hypot(x,y))[edge]+sign*gap)
        np.testing.assert_allclose(z[~edge],sign*1.94)
    w = gap-.044
    np.testing.assert_allclose(shoe.bounds,[[-w,-.026,-1.39],[w,.026,-.92]])
    np.testing.assert_allclose(slide.bounds,[[-.23,-.34,-2.07],[.23,.34,-1.39]])
    assert np.hypot(slide.vertices[:,1],slide.vertices[:,2]+1.73).min()==pytest.approx(.103)


@pytest.mark.parametrize('n,d',list(product(range(5),range(3))))
def test_damage(n,d):
    parts = stack(.124)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.124)


@pytest.mark.parametrize('gap',[.11,.124,.14])
def test_cam(gap):
    parts = stack(gap)
    fit(parts,gap)
    # Bound axial drift across the shoe plus chord error of the milled groove.
    assert 1.24*(np.arctan(.026/.92)+1-np.cos(np.pi/192)) < .044
    assert sum(m.volume for m in parts[1:3])==pytest.approx(96*np.sin(np.pi/96)*(1.15**2-.89**2)*(3.88-2*gap))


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
    assert len(anim['channels'])==3*13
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
    assert moved.isdisjoint(roots) and len(moved)==153*13
    groups = iter(tracks.values())
    for site in parade.SITES:
        cam,reel,slide = [next(groups) for _ in range(3)]
        np.testing.assert_allclose(cam['origin'],site)
        np.testing.assert_allclose(reel['origin'],np.array(site)+[0,3.55,0])
        def phase(track):
            x,y,z,w = track['rotation'].T
            return 2*(w+1j*z)**2
        u = phase(cam)
        np.testing.assert_allclose(phase(reel),u.conj()**3,atol=6e-7)
        p = slide['translation']-site
        np.testing.assert_allclose(p[:,0],1.24*u.real,atol=4.1e-6,rtol=0)
        assert np.max(abs(p[:,1:]))<2e-6 and np.ptp(p[:,0])>2.479
        assert np.unwrap(np.angle(u))[-1]-np.angle(u[0])==pytest.approx(4*np.pi)


def test_export(tmp_path,monkeypatch):
    assert builder('takayama_mayu') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'mayu.glb'
    plates.build(path)
    check(path)
