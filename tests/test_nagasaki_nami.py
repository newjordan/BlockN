import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import nagasaki_nami as parade
from core.architecture.timber_monuments import builder
from scripts import nagasaki_nami_plates as plates


def joint(r):
    return [m for _,m in (*parade.fork(r),*parade.guide())]+[
        parade.rail(3.6,z,r) for z in (-.1,.1)]


def fit(parts,r):
    for i,z in [(0,-.31),(1,.31),(3,0),(4,-.43),(5,.43),(9,-.1),(10,.1)]:
        h = .09 if i<2 else .4 if i==3 else .03 if i<6 else .08
        radius = r+.003 if i<2 or i>8 else r if i==3 else .14
        for x,dx,dz in product((0,3.6) if i>8 else (0,),[-radius,radius],[-h,h]):
            assert np.linalg.norm(parts[i].vertices-[x+dx,0,z+dz],axis=1).min()<1e-8
    for i,low,high in [(2,[-.18,-8.7,-.4],[.18,-.7,.4]),
                       (7,[-.55,-.65,-.63],[.55,-.23,-.45]),
                       (8,[-.55,-.65,.45],[.55,-.23,.63])]:
        np.testing.assert_allclose(parts[i].bounds,[low,high])
    for v in product([-.188,.188],[-.23,0],[-.41,.41]):
        assert np.linalg.norm(parts[6].vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(11),range(3))))
def test_damage(n,d):
    parts = joint(.085)
    fit(parts,.085)
    parts[n].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.085)


@pytest.mark.parametrize('r',[.075,.085,.095])
def test_stock(r):
    parts = joint(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[0,0,2,2,2,2,0,2,2,-2,-2]
    assert r<(r+.003)*np.cos(np.pi/48)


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
    assert len(anim['channels'])==291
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
    assert moved.isdisjoint(roots) and len(moved)==7653
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    def aligned(a,b):
        np.testing.assert_allclose(a,b,atol=6e-6,rtol=0)
    for z in parade.LANES:
        for i in range(25):
            p = next(groups)['translation']
            aligned(p[:,2],z)
            assert np.ptp(p[:,1])>3.99
            assert np.all(p[:,1]-8.7 < -4.8)
            if i:
                aligned(p,endpin)
                guide = next(groups)['translation']
                aligned(guide[:,[0,2]],p[:,[0,2]])
                aligned(guide[:,1],-4.57)
            else:
                aligned(p[:,0],-41)
            if i<24:
                bone = next(groups)
                aligned(bone['translation'],p)
                endpin = p+3.6*radial(bone)
                assert np.all(endpin[:,0]-p[:,0]>3.2)
    assert not list(groups)


def test_export(tmp_path,monkeypatch):
    assert builder('nagasaki_nami') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'nami.glb'
    plates.build(path)
    check(path)
