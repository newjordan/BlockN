from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.hida_joruri import members, moving, hinge, P, BANKS, pivot
from core.architecture.timber_monuments import builder
from scripts import hida_joruri_plates as plates


def fit(parts,r):
    for i,m in enumerate(parts):
        radius = r+.004 if i else r
        for y in ((i-.99,i-.01) if i else (-.12,6.12)):
            for a in np.arange(32)*np.pi/16:
                p = [radius*np.cos(a),y,radius*np.sin(a)]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        if i:
            assert np.max(m.vertices[:,0]*(-1)**(i-1))==pytest.approx(.39)


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in hinge()]
    fit(parts,.075)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('r',[.065,.075,.09])
def test_barrels(r):
    parts = [m for _,m in hinge(r)]
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert r<(r+.004)*np.cos(np.pi/32)
    for a,b in zip(parts[1:],parts[2:]):
        assert b.bounds[0,1]-a.bounds[1,1]==pytest.approx(.02)


def test_stage():
    assert builder('hida_joruri') is members
    c = Counter(r for r,m in members())
    assert (c['pin'],c['tongue'],c['heel'],c['seat'])==(24,72,72,1200)
    assert sum(c[k] for k in 'snow lake sun foil foam pine'.split())==6048


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==24
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    roots = doc['scenes'][0]['nodes']
    t = np.linspace(0,8,193)
    for b,(x,s) in enumerate(BANKS):
        yaw = np.zeros_like(t)
        tip = np.tile(pivot(x,s,0),(len(t),1))
        for i in range(6):
            ch = anim['channels'][6*b+i]
            n = ch['target']['node']
            assert n in (roots if not i else node['children'])
            node = doc['nodes'][n]
            np.testing.assert_allclose(node['translation'],[-s*P,0,0] if i else pivot(x,s,0))
            moved.update(k for k in node['children'] if 'mesh' in doc['nodes'][k])
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],t)
            q = data(sampler['output'])
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            yaw += 2*np.arctan2(q[:,1],q[:,3])
            tip[:,0] -= s*P*np.cos(yaw)
            tip[:,2] += s*P*np.sin(yaw)
        fold = .53*(1-np.cos(t*np.pi*(1 if x>0 else .5)))
        np.testing.assert_allclose(tip[:,2],-7.6,atol=3e-6)
        np.testing.assert_allclose(tip[:,0],x+s*(14-6*P*np.cos(fold)),atol=3e-6)
    assert len(moved)==6300 and moved.isdisjoint(roots)
