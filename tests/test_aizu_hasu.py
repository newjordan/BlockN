import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.aizu_hasu import seat, petal, members, moving, hinges
from core.architecture.timber_monuments import builder
from scripts import aizu_hasu_plates as plates


def fit(parts,r):
    limits = [(-.65,.65,-r,r,r)]
    for s in (-1,1):
        limits.extend([(s*.43-.11,s*.43+.11,-.9,.18,.18),
                       (s*.595-.055,s*.595+.055,-.145,.145,.145)])
    limits.append((-.30,.30,-.15,.58,.15))
    for i,(a,b,c,d,h) in enumerate(limits):
        m = parts[i]
        np.testing.assert_allclose(m.bounds,[[a,c,-h],[b,d,h]])
        if i:
            assert np.min(np.linalg.norm(m.vertices[:,1:],axis=1))==pytest.approx(r+.004*(i==5))


def assembly(r):
    return [m for _,m in seat(r)]+[next(petal(r))[1]]


@pytest.mark.parametrize('part,axis',list(product(range(6),range(3))))
def test_damage(part,axis):
    parts = assembly(.09)
    fit(parts,.09)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.09)


@pytest.mark.parametrize('r',[.07,.09,.11])
def test_stock(r):
    parts = assembly(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert parts[1].volume==pytest.approx(.22*(.36*1.08-area*r*r))
    assert parts[5].volume==pytest.approx(.60*(.30*.73-area*(r+.004)**2))
    assert parts[0].volume==pytest.approx(1.3*area*r*r)
    assert all(m.is_volume for _,m in petal(r))


def test_moving(tmp_path,monkeypatch):
    assert builder('aizu_hasu') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==42
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    frames = list(hinges())
    for j,c in enumerate(anim['channels']):

        n = c['target']['node']
        node = nodes[n]
        sampler = anim['samplers'][c['sampler']]
        q = data(sampler['output'])
        assert q.shape==(385,4)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        pivot,frame = frames[j]
        assert n in roots
        np.testing.assert_allclose(node['translation'],pivot)
        local = q[:,:3]@frame
        np.testing.assert_allclose(local[:,1:],0,atol=1e-7)
        angle = 2*np.arctan2(local[:,0],q[:,3])
        np.testing.assert_allclose(angle,1.32*np.sin(np.linspace(0,np.pi,385)+.49*(j//6))**2,atol=2e-7)
        children = node['children']
        assert len(children)==49 and not moved.intersection(children)
        moved.update(children)
        # Transform exported rib and silk corners back to the tangent frame.
        def corners(i):
            child = nodes[i]
            pos = doc['meshes'][child['mesh']]['primitives'][0]['attributes']['POSITION']
            return (data(pos)+child['matrix'][12:15])@frame
        x,y,z = np.vstack([corners(i) for i in children[1:]]).T
        radial = 1.5+np.sin(angle[:,None])*y+np.cos(angle[:,None])*z
        # Each moving leaf stays in its own 60 degree sector, inside half site pitch.
        assert np.all(radial > np.sqrt(3)*abs(x))
        assert np.hypot(radial,x).max()<6
        assert radial.max()>5.4 and radial.max(axis=1).min()<1.76
    assert len(moved)==2058 and moved.isdisjoint(roots)
