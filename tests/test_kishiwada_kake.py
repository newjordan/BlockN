import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import kishiwada_kake as parade
from core.architecture.timber_monuments import builder
from scripts import kishiwada_kake_plates as plates


def fit(parts,r):
    for m,z,h in zip(parts,[0,-1,-1.11,-.89,-1.7,1,.89,1.11,1.7],
                     [1.65,.08,.03,.03,.05,.08,.03,.03,.05]):
        for dx,dz in product([-r,r],[-h,h]):
            radius = np.sign(dx)*.15 if h==.05 else dx
            assert np.linalg.norm(m.vertices-[radius,0,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(9),range(3))))
def test_damage(n,d):
    parts = [m for _,m in parade.shaft()]
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('r',[.07,.08,.09])
def test_stock(r):
    parts = [m for _,m in parade.shaft(r)]
    fit(parts,r)
    assert all(m.is_volume for m in parts)
    for s,m in zip([-1,1],[parts[1],parts[5]]):
        assert m.euler_number==0
        rim = m.vertices[:,:2]
        rim = rim[np.linalg.norm(rim,axis=1)>.15]
        np.testing.assert_allclose(np.linalg.norm(rim-[s*.3,0],axis=1),.5)
        assert m.volume==pytest.approx(.16*np.pi*(.25-r*r),rel=.002)
    for _,m in list(parade.hammer())+list(parade.workshop('jade')):
        assert m.is_volume


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    tracks = {}
    moved = set()
    roots = doc['scenes'][0]['nodes']
    assert len(anim['channels'])==3*15
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        key = c['target']['path']
        a = data(sampler['output']).astype(float)
        np.testing.assert_allclose(a[[0,-1]],[node[key]]*2,atol=2e-6)
        tracks.setdefault(idx,dict(origin=np.array(node['translation'])))[key] = a
    assert moved.isdisjoint(roots) and len(moved)==31*15
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        drive = next(groups)
        np.testing.assert_allclose(drive['origin'],np.array(site)+[1,-.66,0])
        hits = []
        for s in (-1,1):
            lever = next(groups)
            np.testing.assert_allclose(lever['origin'],np.array(site)+[0,0,s])
            u,v,_ = radial(lever).T
            x,y,_ = (drive['origin']+s*.30*radial(drive)-np.array(site)).T
            np.testing.assert_allclose(x*v-y*u,.66,atol=5e-7)
            assert (x*u+y*v).min()>.42 and (x*u+y*v).max()<1.5
            height = 2.46*v-1.06*u
            assert np.ptp(height)>1.48
            delta = np.unwrap(np.arctan2(v,u))-parade.LOW
            assert delta.min()>=-1e-7 and delta.min()<.0001
            hits.append(np.where((delta[1:]<.001)&(delta[:-1]>=.001))[0])
        assert len(hits[0])==len(hits[1])==4
        np.testing.assert_array_equal(abs(hits[0]-hits[1]),75)


def test_export(tmp_path,monkeypatch):
    assert builder('kishiwada_kake') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'kake.glb'
    plates.build(path)
    check(path)
