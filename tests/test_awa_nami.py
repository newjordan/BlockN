import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.awa_nami import yoke, SITES, moving, members, TIPS
from core.architecture.timber_monuments import builder
from scripts import awa_nami_plates as plates


def fit(parts,w):
    def corners(m,x,y,z):
        for p in product(x,y,z):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    sole,left,right,axle,bush = parts
    for s,m in ((-1,left),(1,right)):
        z = [s*.51,s*.79]
        corners(sole,[-w,w],[-2,-1.4],z)
        corners(m,[-w,w],[-2.1,-1.4],z)
        corners(m,[-.14,.14],[-.14,.14],z)
    for m,h in ((axle,.93),(bush,.48)):
        corners(m,[-.14,.14],[-.14,.14],[-h,h])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('member',range(5))
def test_damage(axis,member):
    parts = [m for _,m in yoke()]
    fit(parts,.22)
    parts[member].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.22)


@pytest.mark.parametrize('w',[.18,.22,.29])
def test_fork(w):
    parts = [m for _,m in yoke(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx(
        1.08*2*.6+2*.28*(1.08*2+.1*2*w-.28**2))
    assert .265*np.cos(np.pi/48)>.26


def test_motion(tmp_path,monkeypatch):
    assert builder('awa_nami') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==110
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,p in enumerate(SITES):
        for b,ch in enumerate(anim['channels'][10*i:10*i+10]):
            target = ch['target']
            assert target['path']=='rotation'
            n = target['node']
            node = doc['nodes'][n]
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,8,193))
            q = data(sampler['output'])
            np.testing.assert_allclose(q[0],node['rotation'])
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            assert not q[:,:2].any()
            a = 2*np.arctan2(q[:,2],q[:,3])
            if not b:
                parent = node
                np.testing.assert_allclose(node['translation'],p)
                tilt = a
                np.testing.assert_allclose(a,.36*np.sin(np.linspace(0,4*np.pi,193)-i*np.pi/4),atol=1e-7)
                positions = []
            else:
                assert n in parent['children']
                tip = TIPS[b-1]
                np.testing.assert_allclose(node['translation'],tip)
                np.testing.assert_allclose(a+tilt,0,atol=1e-7)
                x,y,_ = tip
                positions.append(x*np.cos(tilt)-y*np.sin(tilt))
                assert min(8+x*np.sin(tilt)+y*np.cos(tilt)-2.95)>3
            moved.update(k for k in node['children'] if 'mesh' in doc['nodes'][k])
        assert np.diff(positions,axis=0).min()>1.22
    assert len(moved)==11*(21+9*20) and moved.isdisjoint(doc['scenes'][0]['nodes'])
