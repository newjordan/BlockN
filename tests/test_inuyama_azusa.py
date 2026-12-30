import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import inuyama_azusa as parade
from core.architecture.timber_monuments import builder
from scripts import inuyama_azusa_plates as plates


def joint(r):
    return [m for _,m in (*parade.leaf(0,r),*parade.leaf(1,r),*parade.trigger(r))]


def fit(parts,r):
    seats = []
    for length,layers,half,cap in [(.65,(-.21,.21),.31,.113),(.65,(0,),.31,.113),(.88,(0,),.24,.11)]:
        seats.extend(((0,length),z,.08,r+.003) for z in layers)
        seats.append(((length,),0,half,r))
        seats.extend(((length,),s*(half+.025),.025,cap) for s in (-1,1))
    assert len(parts)==len(seats)
    for m,(stations,z,h,radius) in zip(parts,seats):
        for u,dx,dz in product(stations,[-radius,radius],[-h,h]):
            assert np.linalg.norm(m.vertices-[u+dx,0,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(13),range(3))))
def test_damage(n,d):
    parts = joint(.065)
    parts[n].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_stock(r):
    parts = joint(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,-2,2,2,2]+[-2,2,2,2]*2
    assert r<(r+.003)*np.cos(np.pi/48)
    for i in (0,1,5,9):
        x,y,_ = parts[i].vertices.T
        length = .88 if i==9 else .65
        assert np.hypot(np.minimum(abs(x),abs(x-length)),y).min()==pytest.approx(r+.003)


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
    assert len(anim['channels'])==480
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
    assert moved.isdisjoint(roots) and len(moved)==86*15
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        limbs = [[next(groups) for _ in range(7)] for _ in range(2)]
        upper,lower,nock,trigger = (next(groups) for _ in range(4))
        wrist = nock['translation']
        assert np.ptp(wrist[:,0])>2
        def aligned(a,b):
            np.testing.assert_allclose(a,b,atol=6e-6,rtol=0)
        aligned(upper['origin'],site)
        aligned(upper['origin']+1.58*radial(upper),lower['translation'])
        aligned(lower['translation']+1.58*radial(lower),wrist)
        aligned(trigger['translation'],wrist)
        assert np.ptp(radial(trigger)[:,0])>.36
        for s,chain in zip((-1,1),limbs):
            q = np.array(site)+[3.7,s*.26,0]
            for link in chain[:-1]:
                aligned(link.get('translation',link['origin']),q)
                q = q+.65*radial(link)
            aligned(chain[-1]['translation'],wrist)
            aligned(wrist+4.17*radial(chain[-1]),q)


def test_export(tmp_path,monkeypatch):
    assert builder('inuyama_azusa') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'azusa.glb'
    plates.build(path)
    check(path)
