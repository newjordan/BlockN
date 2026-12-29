import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.takayama_shishi import clevis, jaw, members, moving, SITES
from core.architecture.timber_monuments import builder
from scripts import takayama_shishi_plates as plates


def fit(parts,r):
    limits = [(-1.46,1.46,r,-r,r)]
    for s in (-1,1):
        limits.extend([(s*1.12-.18,s*1.12+.18,.31,-.31,4),
                       (s*1.38-.08,s*1.38+.08,.26,-.26,.26)])
    limits.append((-.92,.92,.24,-3.6,.18))
    for i,(a,b,h,c,d) in enumerate(limits):
        m = parts[i]
        np.testing.assert_allclose(m.bounds,[[a,-h,c],[b,h,d]])
        if i:
            assert np.min(np.linalg.norm(m.vertices[:,1:],axis=1))==pytest.approx(r+.005*(i==5))


def assembly(r):
    return [m for _,m in clevis(r)]+[next(jaw(r))[1]]


@pytest.mark.parametrize('part,axis',list(product(range(6),range(3))))
def test_damage(part,axis):
    parts = assembly(.14)
    fit(parts,.14)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.14)


@pytest.mark.parametrize('r',[.11,.14,.16])
def test_stock(r):
    parts = assembly(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert parts[1].volume==pytest.approx(.36*(.62*4.31-area*r*r))
    assert parts[5].volume==pytest.approx(1.84*(.48*3.78-area*(r+.005)**2))
    # The heel's entire swept circle clears the skull underside.
    assert np.hypot(*parts[5].bounds[1,1:])<.31


def test_moving(tmp_path,monkeypatch):
    assert builder('takayama_shishi') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==11
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):

        n = c['target']['node']
        node = nodes[n]
        sampler = anim['samplers'][c['sampler']]
        q = data(sampler['output'])
        assert q.shape==(385,4)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,1:3].any()
        angle = 2*np.arctan2(q[:,0],q[:,3])
        assert n in roots
        np.testing.assert_allclose(node['translation'],SITES[j])
        np.testing.assert_allclose(angle[0],angle[-1],atol=1e-7)
        assert -.761<angle.min()<-.759 and abs(angle.max())<1e-7
        children = node['children']
        assert len(children)==29 and not moved.intersection(children)
        moved.update(children)
        # Recover the top front corner of a lower tooth from the exported mesh.
        tooth = nodes[children[3]]
        pos = doc['meshes'][tooth['mesh']]['primitives'][0]['attributes']['POSITION']
        vertices = data(pos)+tooth['matrix'][12:15]
        height = np.cos(angle[:,None])*vertices[:,1]-np.sin(angle[:,None])*vertices[:,2]
        assert height.max()<.56 and height.min()<-2.2
    assert len(moved)==319 and moved.isdisjoint(roots)
