import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import takayama_tobi as parade
from core.architecture.timber_monuments import builder
from scripts import takayama_tobi_plates as plates


def joint(r):
    return [m for _,m in (*parade.swing(r),*parade.bearing(r))]


def fit(parts,r):
    seats = [(0,z,.08,r+.003) for z in (-.72,.72)]
    seats += [(3.6,0,.82,r),(3.6,-.855,.035,.134),(3.6,.855,.035,.134)]
    seats += [(0,z,.08,r+.003) for z in (-1,1)]
    seats += [(0,0,1.1,r),(0,-1.135,.035,.134),(0,1.135,.035,.134)]
    assert len(parts)==len(seats)
    for i,(m,(x,z,h,radius)) in enumerate(zip(parts,seats)):
        for u in ([0,3.6] if i<2 else [x]):
            for dx,dz in product([-radius,radius],[-h,h]):
                assert np.linalg.norm(m.vertices-[u+dx,0,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(10),range(3))))
def test_damage(n,d):
    parts = joint(.085)
    parts[n].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.085)


@pytest.mark.parametrize('r',[.075,.085,.095])
def test_stock(r):
    parts = joint(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,-2,2,2,2,0,0,2,2,2]
    assert r<(r+.003)*np.cos(np.pi/48)
    for i in (0,1,5,6):
        x,y,_ = parts[i].vertices.T
        assert np.hypot(np.minimum(abs(x),abs(x-3.6)),y).min()==pytest.approx(r+.003)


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
    assert len(anim['channels'])==45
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
    assert moved.isdisjoint(roots) and len(moved)==33*15
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        left,right,body = (next(groups) for _ in range(3))
        pos = body['translation']
        assert np.ptp(pos[:,0])>5.9
        gaps = []
        for s,g in [(-1,left),(1,right)]:
            np.testing.assert_allclose(g['origin'],np.array(site)+[s*2.8,0,0])
            bar = g['origin']+3.6*radial(g)
            delta = bar-pos-[s*.85,0,0]
            np.testing.assert_allclose(delta[:,1:],0,atol=2e-6)
            gaps.append(s*delta[:,0])
        # One grip remains seated, the other exits only through its open side.
        np.testing.assert_allclose(np.minimum(*gaps),0,atol=5e-6)
        assert np.maximum(*gaps).min()<.001
        for gap in gaps:
            assert (abs(gap)<5e-6).sum()>=300


def test_export(tmp_path,monkeypatch):
    assert builder('takayama_tobi') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'tobi.glb'
    plates.build(path)
    check(path)
