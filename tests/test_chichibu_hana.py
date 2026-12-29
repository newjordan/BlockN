import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.chichibu_hana import collar, spindle, flower, members, SITES
from core.architecture.timber_monuments import builder
from scripts import chichibu_hana_plates as plates


def fit(parts,r):
    shaft,left,right,*bands = parts
    for sign,m in [(-1,left),(1,right)]:
        x,y,z = m.vertices.T
        assert (sign*x>=0).all()
        np.testing.assert_allclose(abs(y),.4)
        np.testing.assert_allclose(np.sort(np.hypot(x,z))[:50],r+.005)
    for j,m in enumerate(bands):
        u = -.54 if j%4<2 else .54
        np.testing.assert_allclose(m.bounds.mean(0),[0 if j%2 else u,-.3 if j<4 else .3,u if j%2 else 0],atol=1e-9)
    x,y,z = shaft.vertices.T
    for level,radii in [(-.41,[r,.36]),(.4,[r,.42])]:
        np.testing.assert_allclose(np.sort(np.hypot(x,z)[np.isclose(y,level)]),np.repeat(radii,48))


@pytest.mark.parametrize('i,d',list(product(range(11),range(3))))
def test_damage(i,d):
    parts = [spindle()]+[m for _,m in collar()]
    fit(parts,.21)
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.21)


@pytest.mark.parametrize('r',[.18,.21,.24])
def test_stock(r):
    parts = [m for _,m in collar(r)]
    fit([spindle(r)]+parts,r)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts[:2])==pytest.approx(.8*(1-24*(r+.005)**2*np.sin(np.pi/24)))
    assert (r+.005)*np.cos(np.pi/48)>r


def test_sweep():
    v = np.vstack([m.vertices for role,m in flower() if role!='spindle'])
    radius = np.hypot(v[:,0],v[:,2])
    assert radius.max()<6 and radius[v[:,1]<.4].min()>4
    for j,(x,h,z) in enumerate(SITES):
        assert all(np.hypot(x-a,z-b)>2*radius.max() for a,_,b in SITES[:j])


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==12
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert idx in roots and node['translation']==list(SITES[j])
        assert len(node['children'])==1142 and c['target']['path']=='rotation'
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        t = np.arange(721)/60
        np.testing.assert_allclose(data(sampler['input']).ravel(),t)
        q = data(sampler['output'])
        assert not q[:,[0,2]].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        angle = np.unwrap(2*np.arctan2(q[:,1],q[:,3]))
        phase = t*np.pi/6
        np.testing.assert_allclose(angle,(-1)**j*(phase+.44*np.sin(phase+j)),atol=1e-7)
    assert len(moved)==13704 and moved.isdisjoint(roots)


def test_animation(tmp_path,monkeypatch):
    assert builder('chichibu_hana') is members
    from core.architecture.chichibu_hana import moving
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)
