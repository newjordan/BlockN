import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kiso_kawabi import bearing, LANES, members, moving, sweep
from core.architecture.timber_monuments import builder
from scripts import kiso_kawabi_plates as plates


def fit(parts,w):
    pile,shoe,drift,peg = parts
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,y,z in product((-.25,.25),(-2.1,-1.1),(-.25,.25)):
        for m in (pile,shoe):
            at(m,[x,y,z])
    for a,b,c in product((-1,1),repeat=3):
        for m,d in [(pile,.65),(pile,.25),(shoe,.25),(drift,.83)]:
            at(m,[a*d,-1.87+b*w,c*w])
        for m,d in [(pile,.65),(pile,.25),(shoe,.25),(peg,.83)]:
            at(m,[a*w,-1.42+b*w,c*d])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in bearing()][:4]
    fit(parts,.07)
    parts[part].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts,.07)


@pytest.mark.parametrize('w',[.05,.07,.09])
def test_socket(w):
    parts = [m for r,m in bearing(w)][:4]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.3**2*1.9+2*.36*(2*w)**2)
    eye = next(sweep())[1]
    assert np.linalg.norm(eye.vertices[:,::2],axis=1).min()*np.cos(np.pi/32)>.23


def test_export(tmp_path,monkeypatch):
    assert builder('kiso_kawabi') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==14
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(337,-1)
    moved = set()
    for i,x in enumerate(LANES):
        outputs = []
        for j,kind in enumerate(('rotation','translation')):
            c = anim['channels'][2*i+j]
            assert c['target']['path']==kind
            node = doc['nodes'][c['target']['node']]
            assert node['translation']==([x,0,-17] if j else [x-4.5,0,0])
            assert len(node['children'])==(29 if j else 229)
            moved.update(node['children'])
            s = anim['samplers'][c['sampler']]
            np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,14,337))
            outputs.append(data(s['output']))
        q,p = outputs
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        assert not q[:,::2].any() and (p[:,0]==x).all()
        z = p[:,2]
        assert z[0]==-17 and z[-1]==17 and (np.diff(z)>=0).all()
        assert z[12*i+102]==0
        # Whenever raft overlaps the swept Z interval, gate is parked along +Z.
        mask = (z+3.04>=-.68)&(z-3.04<=9.26)
        assert np.allclose(q[mask,1],-np.sqrt(.5)) and 3.2+.48<4.5
        assert q[0,1]==q[-1,1]==0
    assert len(moved)==1806 and moved.isdisjoint(doc['scenes'][0]['nodes'])
