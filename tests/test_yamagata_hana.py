import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.yamagata_hana import crown, members, petal, dance, STEP
from core.architecture.timber_monuments import builder
from scripts import yamagata_hana_plates as plates


def fit(parts,t):
    post,table,key = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,z in product((-.65,.65),repeat=2):
        has(post,[x,11,z])
        for h in (11,12):
            has(table,[x,h,z])
    for m,w in [(post,.65),(key,1.45)]:
        for x,z in product((-w,w),(-.26,.26)):
            for h in (12,12.45+x*t):
                has(m,[x,h,z])


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in crown()]
    fit(parts,.12)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('t',[.06,.12,.2])
def test_stock(t):
    parts = [m for r,m in crown(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 44+1.3**2+12*1.9**2*np.sin(STEP)+1.6*.52*.45
    assert sum(m.volume for m in parts)==pytest.approx(stock)


def test_bowl():
    assert builder('yamagata_hana') is members
    c = Counter(r for r,m in members())
    assert (c['jaw'],c['pivot'],c['kawara'],c['seat'])==(48,24,11520,216)
    for r,m in petal():
        x,y,z = m.vertices.T
        # Lower radial bound for all angles, not just the sampled frames.
        low = 3+np.minimum(x-3,(x-3)*np.cos(.48))-np.maximum(y-12,0)*np.sin(.48)
        assert np.all(abs(z)<low*np.tan(STEP/2)),r


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',dance)
    path = tmp_path/'bloom.glb'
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
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
    moved = set()
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==126
        moved.update(node['children'])
        a = (i+.5)*STEP
        np.testing.assert_allclose(node['translation'],[3*np.cos(a),12,3*np.sin(a)])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0].astype(float)
        np.testing.assert_allclose(time,np.linspace(0,16,385))
        q = data(sampler['output'])
        np.testing.assert_allclose(q[0],node['rotation'],atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        np.testing.assert_allclose(q[:,:3]@[-np.sin(a),0,np.cos(a)],
                                   np.sin(.12*(1+np.cos(time*np.pi/8-3*a))),atol=1e-7)
    assert len(moved)==3024
