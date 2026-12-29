import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.inuyama_tobi import bearings, rotor, SITES, moving, members
from core.architecture.timber_monuments import builder
from scripts import inuyama_tobi_plates as plates


def assembly(r):
    return [m for _,m in (*bearings(r),*rotor(r))]


def fit(parts,r):
    shaft = parts[2]
    np.testing.assert_allclose(shaft.bounds,[[-1.9,-.21,-.21],[1.9,.21,.21]])
    for i,s in enumerate((-1,1)):
        for m,x,w,h,y,z,bore in [(parts[i],1.52,.2,.32,-.32,6.52,r+.005),
                                 (parts[3+2*i],1.815,.085,.25,-.25,.25,r),
                                 (parts[4+2*i],.86,.16,.27,-1.63,.27,.21)]:
            np.testing.assert_allclose(m.bounds,[[s*x-w,y,-h],[s*x+w,h,z]])
            assert np.linalg.norm(m.vertices[:,1:],axis=1).min()==pytest.approx(bore)
        ring = shaft.vertices[np.isclose(shaft.vertices[:,0],s*1.31)]
        np.testing.assert_allclose(np.sort(np.linalg.norm(ring[:,1:],axis=1)),np.repeat([r,.21],48))


@pytest.mark.parametrize('i,axis',list(product(range(7),range(3))))
def test_damage(i,axis):
    parts = assembly(.14)
    fit(parts,.14)
    parts[i].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.14)


@pytest.mark.parametrize('r',[.115,.14,.17])
def test_stock(r):
    parts = assembly(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert parts[2].volume==pytest.approx(area*(2.62*.21**2+1.18*r*r))
    assert parts[0].volume==pytest.approx(.4*(.64*6.84-area*(r+.005)**2))
    assert parts[4].volume==pytest.approx(.32*(.54*1.9-area*.21**2))


def test_tumble(tmp_path,monkeypatch):
    assert builder('inuyama_tobi') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==18
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    def motion(k):
        c = anim['channels'][k]
        sampler = anim['samplers'][c['sampler']]
        q = data(sampler['output'])
        assert q.shape==(481,4) and not q[:,1:3].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        np.testing.assert_allclose(q[0],q[-1],atol=1e-7)
        return c['target']['node'],2*np.unwrap(np.arctan2(q[:,0],q[:,3]))
    for j,p in enumerate(SITES):
        a,turn = motion(2*j)
        b,tuck = motion(2*j+1)
        assert a in roots and b not in roots and nodes[a]['children'][-1]==b
        np.testing.assert_allclose(nodes[a]['translation'],p)
        np.testing.assert_allclose(nodes[b]['translation'],[0,-2.95,0])
        assert turn[-1]-turn[0]==pytest.approx((-1)**j*4*np.pi)
        assert tuck.max()==pytest.approx(1.41) and tuck.min()<1e-7
        assert np.cos(turn[tuck.argmax()])==pytest.approx(-1)
        children = nodes[a]['children'][:-1]+nodes[b]['children']
        moved.update(children)
        sole = nodes[children[-1]]
        pos = doc['meshes'][sole['mesh']]['primitives'][0]['attributes']['POSITION']
        v = data(pos)+sole['matrix'][12:15]
        sweep = np.exp(1j*turn[:,None])*(-2.95+np.exp(1j*tuck[:,None])*(v[:,1]+1j*v[:,2]))
        assert sweep.real.min()<-4.59 and sweep.real.max()>3 and sweep.imag.max()<5
    assert len(moved)==306 and moved.isdisjoint(roots)
