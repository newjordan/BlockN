import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import handa_cha as parade
from core.architecture.timber_monuments import builder
from scripts import handa_cha_plates as plates


def joint(r):
    parts = list(parade.crossbar(r))[:7]
    parts.extend(p for p in parade.rocker(r) if p[0]=='rocker')
    return [m for _,m in parts]


def fit(parts,r):
    for m,z,h,radius in zip(parts,[-1.22,1.22,0,-1.11,-1.36,1.11,1.36,-1,1],
                            [.08,.08,1.31,.02,.05,.02,.05,.08,.08],
                            [r+.003,r+.003,r,r+.003,.117,r+.003,.117,r+.003,r+.003]):
        for dx,dz in product([-radius,radius],[-h,h]):
            assert np.linalg.norm(m.vertices-[dx,0,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(9),range(3))))
def test_damage(n,d):
    parts = joint(.065)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_stock(r):
    parts = joint(r)
    fit(parts,r)
    assert r<(r+.003)*np.cos(np.pi/48)
    assert all(m.is_volume for m in parts)
    for m,length in zip(parts[:2]+parts[-2:],[parade.PITCH]*2+[parade.HEIGHT]*2):
        assert m.euler_number==-2
        assert np.linalg.norm(m.vertices[:,:2]-[length,0],axis=1).min()==pytest.approx(r+.003)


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
    assert moved.isdisjoint(roots) and len(moved)==82*15
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        rear,front,tray = next(groups),next(groups),next(groups)
        assert 'rotation' not in tray
        for link,dx in [(rear,0),(front,parade.PITCH)]:
            offset = np.array([dx,0,0])
            np.testing.assert_allclose(link['origin'],site+offset)
            top = link['origin']+parade.HEIGHT*radial(link)
            np.testing.assert_allclose(top,tray['translation']+offset,atol=6e-6,rtol=0)
        assert np.ptp(tray['translation'][:,0])>1.79
        assert np.ptp(tray['translation'][:,1])>.73


def test_export(tmp_path,monkeypatch):
    assert builder('handa_cha') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'handa.glb'
    plates.build(path)
    check(path)
