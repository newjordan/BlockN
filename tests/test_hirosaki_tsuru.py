import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.hirosaki_tsuru import fork, tongue, members, moving, SITES, PITCH
from core.architecture.timber_monuments import builder
from scripts import hirosaki_tsuru_plates as plates


def fit(parts,r):
    np.testing.assert_allclose(parts[0].bounds,[[-.42,-r,-r],[.42,r,r]])
    for i,s in enumerate((-1,1)):
        x = s*.275
        cheek = parts[1+2*i]
        np.testing.assert_allclose(cheek.bounds,[[x-.115,-.84,-.22],[x+.115,.22,.22]])
        assert np.min(np.linalg.norm(cheek.vertices[:,1:],axis=1))==pytest.approx(r)
        x = s*.47
        np.testing.assert_allclose(parts[2+2*i].bounds,[[x-.05,-.17,-.17],[x+.05,.17,.17]])
    np.testing.assert_allclose(parts[-1].bounds,[[-.15,-.22,-.22],[.15,.84,.22]])
    assert np.min(np.linalg.norm(parts[-1].vertices[:,1:],axis=1))==pytest.approx(r+.005)


def assembly(r):
    return [m for _,m in fork(r)]+[tongue(r)]


@pytest.mark.parametrize('part,axis',list(product(range(6),range(3))))
def test_damage(part,axis):
    parts = assembly(.11)
    fit(parts,.11)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.11)


@pytest.mark.parametrize('r',[.09,.11,.13])
def test_stock(r):
    parts = assembly(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert parts[1].volume==pytest.approx(.23*(.44*1.06-area*r*r))
    assert parts[-1].volume==pytest.approx(.30*(.44*1.06-area*(r+.005)**2))


def test_moving(tmp_path,monkeypatch):
    assert builder('hirosaki_tsuru') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==45
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        bay,k = divmod(j,5)
        n = c['target']['node']
        node = nodes[n]
        sampler = anim['samplers'][c['sampler']]
        q = data(sampler['output'])
        assert q.shape==(385,4)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,1:3].any()
        angle = 2*np.arctan2(q[:,0],q[:,3])
        if not k:
            assert n in roots
            np.testing.assert_allclose(node['translation'],SITES[bay])
            tilt = rise = drift = 0
        else:
            assert n in parent['children'] and n not in roots
            np.testing.assert_allclose(node['translation'],[0,PITCH,0])
        parent = node
        tilt = tilt+angle
        children = node['children']
        if k<4:
            rise = rise+PITCH*np.cos(tilt)
            drift = drift+PITCH*np.sin(tilt)
            children = children[:-1]
        else:
            np.testing.assert_allclose(tilt,0,atol=3e-7)
            np.testing.assert_allclose(drift,0,atol=1e-6)
            assert np.ptp(rise)>2
        assert not moved.intersection(children)
        moved.update(children)
    assert len(moved)==306 and moved.isdisjoint(roots)
