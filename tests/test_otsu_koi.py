import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import otsu_koi as fleet
from core.architecture.timber_monuments import builder
from scripts import otsu_koi_plates as plates


def fit(parts,w):
    for m,(a,b,z0,z1) in zip(parts,[(.12,.2,-.28,.68),(.12,.34,-.25,.25),(.2,.34,-.12,.12)]):
        for s,y,z in product([-w,w],[a,b],[z0,z1]):
            assert np.linalg.norm(m.vertices-[s,y,z],axis=1).min()<1e-8
    for m,y in zip(parts[2:4],[.2,-.2]):
        for x,z in product([-.2,.2],[-.12,.12]):
            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(4),range(3))))
def test_damage(n,d):
    parts = list(dict(fleet.sprocket()).values())
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('w',[.04,.06,.08])
def test_stock(w):
    parts = list(dict(fleet.sprocket(w)).values())
    fit(parts,w)
    assert all(m.is_volume for m in parts)
    assert parts[0].volume+.16*w*.96==pytest.approx(.16*.96)
    assert parts[2].volume+2*w*.14*.24==pytest.approx(parts[3].volume)
    assert dict(fleet.link(1))['link'].euler_number==-2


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
    assert len(anim['channels'])==98*len(fleet.SITES)
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        key = c['target']['path']
        a = data(sampler['output']).astype(float)
        np.testing.assert_allclose(abs(a[[0,-1]]),np.abs([node[key]]*2),atol=2e-6)
        tracks.setdefault(idx,dict(origin=np.array(node['translation'])))[key] = a
    assert moved.isdisjoint(roots) and len(moved)==276*len(fleet.SITES)
    groups = iter(tracks.values())
    def theta(track):
        q = track['rotation']
        return 2*np.arctan2(q[:,2],q[:,3])
    for j,site in enumerate(fleet.SITES):
        bottom,top = next(groups),next(groups)
        np.testing.assert_allclose(top['origin']-bottom['origin'],[0,8.64,0])
        angle = np.unwrap(theta(bottom))
        np.testing.assert_allclose(angle,np.arange(601)*8*np.pi/600,atol=2e-7)
        np.testing.assert_allclose(theta(top),theta(bottom))
        chain = [next(groups) for _ in range(48)]
        p = np.array([g['translation'] for g in chain])-site
        delta = np.roll(p,-1,axis=0)-p
        a = np.array([theta(g) for g in chain])+np.arctan2(delta[:,0,1],delta[:,0,0])[:,None]
        np.testing.assert_allclose(delta[:,:,:2],.48*np.stack([np.cos(a),np.sin(a)],axis=-1),atol=9e-6,rtol=0)
        assert np.ptp(p[::12,:,1],axis=1).min()>10.49
        for h in (0,8.64):
            x,y,_ = (p-[0,h,0]).transpose(2,0,1)
            engaged = y<=0 if not h else y>=0
            assert engaged.sum(0).min()>=6
            np.testing.assert_allclose(np.hypot(x,y)[engaged],.24/np.sin(np.pi/12),atol=4e-6)
            err = np.sin(6*(np.arctan2(y,x)-angle+np.pi/12))
            assert abs(err[engaged]).max()<3e-5


def test_export(tmp_path,monkeypatch):
    assert builder('otsu_koi') is fleet.members and len(fleet.SITES)==9
    monkeypatch.setattr(fleet,'SITES',fleet.SITES[:1])
    monkeypatch.setattr(plates,'members',fleet.moving)
    path = tmp_path/'koi.glb'
    plates.build(path)
    check(path)
