import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.uwajima_oni import scarf, moving, members, SITES
from core.architecture.timber_monuments import builder
from scripts import uwajima_oni_plates as plates


def fit(parts,t):
    for i,m in enumerate(parts[:2]):
        np.testing.assert_allclose(m.bounds,[[-.4,(.4,3)[i],-.4],[.4,(6,8.6)[i],.4]])
        for a,b in ((.22,3.36),(-.22,5.64)):
            assert set(product([a],[b],[-.4,.4])) <= set(map(tuple,m.vertices))
        for s in (-1,1):
            x,y,z = m.vertices.T
            slot = (abs(y-4.5-s*.66)<.13)&(abs(z)<.18)
            assert slot.sum()==12
            np.testing.assert_allclose(z[slot],np.where(z[slot]>0,.12+s*t*x[slot],-.12))
    for s,m in zip((-1,1),parts[2:]):
        x,y,z = m.vertices.T
        np.testing.assert_allclose(abs(x),.62)
        np.testing.assert_allclose(abs(y-4.5-s*.66),.12)
        np.testing.assert_allclose(z,np.where(z>0,.12+s*t*x,-.12))


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in scarf()]
    fit(parts,.06)
    parts[i].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('t',[.04,.06,.1])
def test_stock(t):
    parts = [m for _,m in scarf(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.8**2*8.2+2*.44*.24**2)
    assert .206*np.cos(np.pi/48)>.2


def test_charge(tmp_path,monkeypatch):
    assert builder('uwajima_oni') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==22
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,p in enumerate(SITES):
        angles = []
        for k in range(2):
            c = anim['channels'][2*j+k]
            idx = c['target']['node']
            assert c['target']['path']=='rotation'
            if k:
                assert idx not in roots and idx==child
            else:
                assert idx in roots
                child = nodes[idx]['children'][-1]
            np.testing.assert_allclose(nodes[idx]['translation'],(0,9,0) if k else p)
            ids = nodes[idx]['children']
            assert len(ids)==(716 if k else 20)
            moved.update(ids if k else ids[:-1])
            sampler = anim['samplers'][c['sampler']]
            t = np.arange(481)/60
            np.testing.assert_allclose(data(sampler['input']).ravel(),t)
            q = data(sampler['output'])
            assert q.shape==(481,4) and not q[:,1:3].any()
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            angles.append(2*np.arctan2(q[:,0],q[:,3]))
        attack = np.sin(np.pi*t/4)**2*(1+np.cos(np.pi*(t-j/5)))/2
        np.testing.assert_allclose(angles[0],-1.08*attack,atol=1e-7)
        np.testing.assert_allclose(sum(angles),-.22*attack,atol=2e-7)
    assert len(moved)==8085 and moved.isdisjoint(roots)
