import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import hida_bangasa as parade
from core.architecture.timber_monuments import builder
from scripts import hida_bangasa_plates as plates


def stack(r):
    _,ear,peg,*_ = parade.hub(False,r)
    return [ear[1],peg[1],*(parade.blade(z,r).apply_translation([1,0,0]) for z in (-.1,.1))]


def fit(parts,r):
    for m,z,w,bore in zip(parts,[0,0,-.1,.1],[.04,.15,.04,.04],[r+.003,r,r+.003,r+.003]):
        for x,h in product([1-bore,1+bore],[z-w,z+w]):
            assert np.linalg.norm(m.vertices-[x,0,h],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(4),range(3))))
def test_damage(n,d):
    parts = stack(.052)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.052)


@pytest.mark.parametrize('r',[.045,.052,.06])
def test_fork(r):
    fit(stack(r),r)
    assert r<(r+.003)*np.cos(np.pi/48)
    for top in (True,False):
        parts = list(parade.hub(top,r))
        assert len(parts)==49+12*top and all(m.is_volume for _,m in parts)
        assert .29*np.cos(np.pi/12)>.275
        m = parade.blade(0,r,top)
        assert m.is_volume and m.euler_number==-2
        assert np.linalg.norm(m.vertices[:,:2]-[2.4,0],axis=1).min()==pytest.approx(r+.003)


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
    assert len(anim['channels'])==85*9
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
    assert moved.isdisjoint(roots) and len(moved)==661*9
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        runner = next(groups)['translation']
        assert np.ptp(runner[:,1])>2.96
        seams = []
        for i in range(12):
            rib,stay,left,right = [next(groups) for _ in range(4)]
            u = radial(rib)
            shoulder = rib['origin']+2.4*u
            np.testing.assert_allclose(shoulder,stay['translation']+2.4*radial(stay),atol=4e-6,rtol=0)
            np.testing.assert_allclose(stay['translation'],runner+(rib['origin']-site),atol=5e-6,rtol=0)
            assert np.ptp(np.linalg.norm((rib['origin']+4.8*u-site)[:,::2],axis=1))>2.81
            pair = []
            for g in (left,right):
                np.testing.assert_array_equal(g['rotation'],rib['rotation'])
                offset = g['origin']-rib['origin']
                pair.append(g['origin']+4.75*(u+offset*g['scale'][:,2:]))
            seams.append(pair)
        for i,p in enumerate(seams):
            np.testing.assert_allclose(p[0],seams[(i+1)%12][1],atol=2e-6,rtol=0)


def test_export(tmp_path,monkeypatch):
    assert builder('hida_bangasa') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'hida.glb'
    plates.build(path)
    check(path)
