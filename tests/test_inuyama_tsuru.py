import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import inuyama_tsuru as parade
from core.architecture.timber_monuments import builder
from scripts import inuyama_tsuru_plates as plates


def stack(r):
    horn,peg,*_ = parade.wrist(r)
    return [horn[1],peg[1],*(m for _,m in parade.fork(False,r))]


def fit(parts,r):
    for m,z,w,bore in zip(parts,[0,0,-.21,.21],[.08,.31,.08,.08],[r+.003,r,r+.003,r+.003]):
        for x,h in product([-bore,bore],[z-w,z+w]):
            assert np.linalg.norm(m.vertices-[x,0,h],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(4),range(3))))
def test_damage(n,d):
    parts = stack(.065)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_fork(r):
    fit(stack(r),r)
    assert r<(r+.003)*np.cos(np.pi/48)
    for length in (1.2,2,2.4):
        m = parade.rail(length,.21,r)
        assert m.is_volume and m.euler_number==-2
        assert np.linalg.norm(m.vertices[:,:2]-[length,0],axis=1).min()==pytest.approx(r+.003)
    assert all(m.is_volume for _,m in parade.wrist(r))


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
    assert len(anim['channels'])==10*11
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
    assert moved.isdisjoint(roots) and len(moved)==104*11
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        for sign in (1,-1):
            upper,lower,wrist = [next(groups) for _ in range(3)]
            c = upper['origin']+2.4*radial(upper)
            d = lower['origin']+2*radial(lower)
            np.testing.assert_allclose(c,wrist['translation'],atol=6e-6,rtol=0)
            np.testing.assert_allclose(d,wrist['translation']+1.2*radial(wrist),atol=6e-6,rtol=0)
            u = radial(wrist)
            tip = c[:,1]+2.48*sign*u[:,0]
            assert np.ptp(tip)>4.4
        neck,fish = next(groups),next(groups)
        x,y,z,w = neck['rotation'].T
        up = np.column_stack([2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)])
        np.testing.assert_allclose(fish['translation'],neck['origin']+3.55*radial(neck)+.24*up,atol=6e-6,rtol=0)
        assert np.ptp(fish['translation'][:,1])>5.1


def test_export(tmp_path,monkeypatch):
    assert builder('inuyama_tsuru') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'tsuru.glb'
    plates.build(path)
    check(path)
