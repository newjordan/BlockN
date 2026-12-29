import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.kofu_hi import lintel, members, shutter, ring
from core.architecture.timber_monuments import builder
from scripts import kofu_hi_plates as plates


def fit(parts,t):
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,i in [(-1,1),(1,5)]:
        post,key,bush,hanger = parts[i:i+4]
        for x,z,h in product((-.12,.12),(-.14,.14),(1.2,1.6)):
            for m in [post,parts[0]]:
                has(m,[s*1.36+x,h,z])
        for m,w in [(post,.14),(key,.48)]:
            for x,z in product((-.05,.05),(-w,w)):
                for h in (1.6,1.76+s*t*z):
                    has(m,[s*1.36+x,h,z])
        for x,z in product((-.08,.08),(-.19,.19)):
            for m in (bush,hanger):
                has(m,[s*1.04+x,.19,z])


@pytest.mark.parametrize('part',range(9))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in lintel()]
    fit(parts,.12)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('t',[.06,.12,.2])
def test_stock(t):
    parts = [m for r,m in lintel(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 3.2*.4*.52+2*(.48*.52*6.4+.24*.28*.36+.1*.16*.68)
    assert sum(parts[i].volume for i in (0,1,2,5,6))==pytest.approx(stock)


def test_tower():
    assert builder('kofu_hi') is members
    c = Counter(r for r,m in members())
    assert (c['shaft'],c['tusk'],c['ballast'],c['tread'])==(12,24,12,100)
    assert c['kawara']>16000
    for r,m in shutter():
        x,y,z = m.vertices.T
        # Rotation preserves radius; clear fourth hip and inward screen throughout.
        assert np.hypot(y,z).max()<28.2-(22.97+1.28+.55+.16)
        assert np.hypot(np.maximum(y,0),z).max()<1.12
        if r!='shaft':
            assert abs(x).max()<.96


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',lambda:ring(shutter))
    path = tmp_path/'relay.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==12
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
    moved = set()
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==36
        moved.update(node['children'])
        a = (i//3)*np.pi/2
        x = 3.2*(i%3-1)
        np.testing.assert_allclose(node['translation'],[x*np.cos(a)+5.4*np.sin(a),28.2,x*np.sin(a)-5.4*np.cos(a)])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0].astype(float)
        np.testing.assert_allclose(time,np.linspace(0,16,385))
        q = data(sampler['output'])
        np.testing.assert_allclose(q[0],node['rotation'],atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        np.testing.assert_allclose(q[:,:3]@[np.cos(a),0,np.sin(a)],
                                   np.sin(.375*(1+np.cos(time*np.pi/8-i*np.pi/6))),atol=1e-7)
    assert len(moved)==432
