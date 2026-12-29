import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.gion_hashigo import fork, stringers, members, moving, SITES, N, PITCH
from core.architecture.timber_monuments import builder
from scripts import gion_hashigo_plates as plates


def fit(parts,r):
    np.testing.assert_allclose(parts[0].bounds,[[-1.8,-r,-r],[1.8,r,r]])
    for i,s in enumerate((-1,1)):
        for j in range(2):
            x = s*(1.115+.47*j)
            m = parts[1+3*i+j]
            np.testing.assert_allclose(m.bounds,[[x-.095,-.28,-.28],[x+.095,.28,3.2]])
            for u in (x-.095,x+.095):
                assert np.any(np.linalg.norm(m.vertices-[u,0,-r],axis=1)<1e-8)
        x = s*1.86
        np.testing.assert_allclose(parts[3+3*i].bounds,[[x-.06,-.19,-.19],[x+.06,.19,.19]])
        root = parts[7+i]
        np.testing.assert_allclose(root.bounds,[[s*1.35-.135,-.24,-.24],[s*1.35+.135,.24,.24]])
        assert np.min(np.linalg.norm(root.vertices[:,1:],axis=1))==pytest.approx(r+.004)


def assembly(r):
    return [m for _,m in fork(r)]+[m for role,m in stringers(r) if role=='root']


@pytest.mark.parametrize('part,axis',list(product(range(9),range(3))))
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
    assert parts[1].volume==pytest.approx(.19*(.56*3.48-area*r*r))
    assert parts[7].volume==pytest.approx(.27*(.48**2-area*(r+.004)**2))
    links = [m for _,m in stringers(r)][:N+1]
    for a,b in zip(links,links[1:]):
        assert a.bounds[0,2]==pytest.approx(b.bounds[1,2])


def test_moving(tmp_path,monkeypatch):
    assert builder('gion_hashigo') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==162
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        bay,k = divmod(j,N+1)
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
            parent = node
            swing = angle
            np.testing.assert_allclose(swing[[0,192,-1]],[-np.pi/6,1.65-np.pi/6,-np.pi/6])
            assert np.min(4.2+N*PITCH*np.sin(swing)-.072*(np.cos(swing)+abs(np.sin(swing))))>0
            children = node['children'][:2*(N+1)]
        else:
            assert n in parent['children'] and n not in roots
            np.testing.assert_allclose(node['translation'],[0,0,-k*PITCH])
            np.testing.assert_allclose(angle+swing,0,atol=1e-7)
            children = node['children']
        assert not moved.intersection(children)
        moved.update(children)
    assert len(moved)==783 and moved.isdisjoint(roots)
