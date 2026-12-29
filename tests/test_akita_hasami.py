import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import akita_hasami as lift
from core.architecture.timber_monuments import builder
from scripts import akita_hasami_plates as plates


def joint(r):
    return [m for s in (-1,1) for _,m in lift.arms(s,r)]+[m for _,m in lift.axle(False,r)]


def fit(parts,r):
    for i,m in enumerate(parts[:4]):
        x,y,z = m.vertices.T
        np.testing.assert_allclose(abs(z-(-1.5+3*(i%2)-.18+.36*(i//2))),.175)
        for u in (-5,0,5):
            np.testing.assert_allclose(np.sort(np.hypot(x-u,y))[:64],r+.006)
    for m,z in zip(parts[4:],[0,-2.05,2.05]):
        np.testing.assert_allclose(m.bounds.mean(0),[0,0,z],atol=1e-8)
        np.testing.assert_allclose(np.sort(np.hypot(*m.vertices.T[:2]))[2:96],r)


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_shift(i,d):
    parts = joint(.16)
    fit(parts,.16)
    parts[i].apply_translation(np.eye(3)[d]*.025)
    with pytest.raises(AssertionError):
        fit(parts,.16)


@pytest.mark.parametrize('r',[.13,.16,.19])
def test_bores(r):
    parts = joint(r)
    fit(parts,r)
    assert all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx(.35*(10.64*.64-48*(r+.006)**2*np.sin(np.pi/16)))
    assert (r+.006)*np.cos(np.pi/32)>r
    assert .32*np.sqrt(2)<.52  # corners clear both tracks


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==160
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j in range(16):
        tracks = []
        for c in anim['channels'][10*j:10*j+10]:
            idx = c['target']['node']
            assert idx in roots
            node = doc['nodes'][idx]
            moved.update(node['children'])
            sampler = anim['samplers'][c['sampler']]
            t = np.arange(481)/60
            np.testing.assert_allclose(data(sampler['input']).ravel(),t)
            v = data(sampler['output'])
            np.testing.assert_allclose(v[0],node[c['target']['path']])
            np.testing.assert_allclose(v[0],v[-1])
            tracks.append(v)
        left,q,right,p,hub,bl,tl,br,tr,deck = tracks
        np.testing.assert_allclose(deck[:,1],1.2+10*np.sin(.86+.34*np.sin(np.pi*t/4+j*1.3)),atol=1e-6)
        for center,quat,lower,upper in [(left,q,br,tl),(right,p,bl,tr)]:
            np.testing.assert_allclose(center,hub)
            np.testing.assert_allclose(np.linalg.norm(quat,axis=1),1,atol=1e-7)
            x,y,z,w = quat.T
            assert not x.any() and not y.any()
            axis = np.sign(z)[:,None]*np.column_stack((w*w-z*z,2*w*z,x))
            np.testing.assert_allclose(center+5*axis,upper,atol=6e-6)
            np.testing.assert_allclose(center-5*axis,lower,atol=6e-6)
            np.testing.assert_allclose(lower[:,1],1.2)
            np.testing.assert_allclose(upper[:,1],deck[:,1])
            assert np.max(abs(lower[:,0]-deck[:,0]))+.52<5.55
    assert moved.isdisjoint(roots) and len(moved)==16*(19+2+36+3+768)


def test_animation(tmp_path,monkeypatch):
    assert builder('akita_hasami') is lift.members
    monkeypatch.setattr(plates,'members',lift.moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)
