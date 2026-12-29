from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.ise_koro import members, moving, frame, SEATS, SITES
from core.architecture.timber_monuments import builder
from scripts import ise_koro_plates as plates


def fit(parts,w):
    for j,a in enumerate(SEATS):
        beam = parts[2+6*j]
        for k,b in enumerate((-1.5,1.5)):
            key = parts[3+6*j+k]
            for m,levels in ((parts[k],(.8,1.4)),(beam,(.96,1.24)),(key,(.8,1.7))):
                for s,y,t in product((-1,1),levels,(-1,1)):
                    p = [a+s*(.12+w*(y-1.1)),y,b+.12*t]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',[0,1,2,3,4,8,9,10,14,15,16])
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in frame()]
    fit(parts,.04)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.04)


@pytest.mark.parametrize('w',[.02,.04,.06])
def test_stock(w):
    parts = list(frame(w))
    fit([m for r,m in parts],w)
    assert all(m.is_volume and m.body_count==1 for r,m in parts)
    total = sum(m.volume for r,m in parts if r not in ('bed','stop'))
    assert total==pytest.approx(24*.6*.8+3*.8*.28*2.8+6*.3*.24*(.24+.9*w))


def test_procession():
    assert builder('ise_koro') is members
    c = Counter(r for r,m in members())
    assert (c['mune'],c['trunk'],c['roller'],c['drive'],c['stretcher'])==(2,8,80,48,24)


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
    assert len(anim['channels'])==168
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(x,z) in enumerate(SITES):
        for j,ch in enumerate(anim['channels'][21*i:21*i+21]):
            target = ch['target']
            node = doc['nodes'][target['node']]
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,8,193))
            v = data(sampler['output'])
            if j==0 or j%2:
                assert target['path']=='translation'
                moved.update(node['children'])
                dx = v[:,0]-v[0,0]
                if not j:
                    travel = dx
                    assert travel[-1]==6 and np.all(np.diff(travel)>=0)
                else:
                    np.testing.assert_allclose(2*dx,travel,atol=6e-6)
                    assert np.all(v[:,1]==np.float32(.4))
                    assert np.all(v[:,2]==z)
                    rotor = target['node']
            else:
                assert target==dict(node=rotor,path='rotation')
                np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=1e-7)
                angle = 2*np.unwrap(np.arctan2(v[:,2],v[:,3]))
                np.testing.assert_allclose(-.4*angle,dx,atol=3e-6)
    assert len(moved)==584 and moved.isdisjoint(doc['scenes'][0]['nodes'])
