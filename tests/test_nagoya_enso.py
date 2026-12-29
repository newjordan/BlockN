import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import nagoya_enso as dolls
from core.architecture.timber_monuments import builder
from scripts import nagoya_enso_plates as plates


def fit(m,n,r):
    for x in np.arange(n+1)*1.2:
        for z in (-.08,.08):
            for sign in (-1,1):
                assert np.linalg.norm(m.vertices-[x,sign*(r+.003),z],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product((1,2),range(3))))
def test_damage(n,d):
    m = dolls.beam(n,0).apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(m,n,.065)


@pytest.mark.parametrize('r',[.05,.065,.08])
def test_bores(r):
    for n in (1,2):
        m = dolls.beam(n,0,r)
        fit(m,n,r)
        assert m.is_volume and m.euler_number==-2*n
        hole = 24*(r+.003)**2*np.sin(np.pi/24)
        assert m.volume==pytest.approx(.16*(.32*(1.2*n+.32)-(n+1)*hole))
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
    assert len(anim['channels'])==16*len(dolls.SITES)+72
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
    assert moved.isdisjoint(roots) and len(moved)==2*(72+22)*len(dolls.SITES)
    groups = iter(tracks.values())
    for site in dolls.SITES:
        for s in (-1,1):
            ab,ac,cd,bp,brush = [next(groups) for _ in range(5)]
            o = ab['origin']
            a,c,b,p = [g['translation'] for g in (ac,cd,bp,brush)]
            np.testing.assert_allclose(o,np.add(site,[s,5,0]))
            np.testing.assert_allclose(2*c-o,p,atol=8e-6)
            np.testing.assert_allclose(2*a-o,b,atol=8e-6)
            phi = np.arange(601)*np.pi/300
            np.testing.assert_allclose(p,site+dolls.stroke(phi,s),atol=5e-6)
            u = ac['origin']-o
            h = cd['origin']-ac['origin']
            for track,v,rest in [(ab,a-o,u),(ac,c-a,h),(cd,(b+p)/2-c,u),(bp,(p-b)/2,h)]:
                np.testing.assert_allclose(np.linalg.norm(v,axis=1),1.2,atol=6e-6)
                q = track['rotation']
                angle = 2*np.arctan2(q[:,2],q[:,3])
                w = rest*np.cos(angle[:,None])+np.cross([0,0,1],rest)*np.sin(angle[:,None])
                np.testing.assert_allclose(w,v,atol=9e-6)
    for i in range(72):
        depth = next(groups)['translation'][:,2]
        np.testing.assert_array_equal(depth>.04,(np.arange(601)>0)&(np.arange(601)*72<i*600))


def test_export(tmp_path):
    assert builder('nagoya_enso') is dolls.members and len(dolls.SITES)==9
    path = tmp_path/'dolls.glb'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plates,'members',dolls.moving)
        plates.build(path)
    check(path)
