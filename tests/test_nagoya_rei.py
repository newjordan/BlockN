import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import nagoya_rei as dolls
from core.architecture.timber_monuments import builder
from scripts import nagoya_rei_plates as plates


def joint(r):
    return list(dolls.standard(1,r))+[('link',dolls.bar(1,r=r).apply_translation([0,y,0])) for y in (0,1.2)]


def fit(parts,r):
    for i,(role,m) in enumerate(parts):
        if role=='stile':
            stations = [(0,0),(0,1.2)]
            z = 1.2,1.36
        elif role=='link':
            stations = [(x,(i-7)*1.2) for x in (0,2.4)]
            z = 1.4,1.56
        else:
            stations = [(0,1.2*((i-1)//3))]
            z = [(1.18,1.58),(1.58,1.64),(1.12,1.18)][(i-1)%3]
        radius = {'stile':r+.003,'link':r+.003,'boss':.128}.get(role,r)
        for (x,y),h,d in product(stations,z,[-radius,radius]):
            assert np.linalg.norm(m.vertices-[x+d,y,h],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(9),range(3))))
def test_damage(n,d):
    parts = joint(.085)
    parts[n][1].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.085)


@pytest.mark.parametrize('r',[.07,.085,.1])
def test_bores(r):
    parts = joint(r)
    fit(parts,r)
    assert r<(r+.003)*np.cos(np.pi/48)
    for role,m in parts:
        assert m.is_volume
        if role in ('link','stile'):
            holes = 48*(r+.003)**2*np.sin(np.pi/24)
            assert m.euler_number==-2
            assert m.volume==pytest.approx(.16*(.32*(2.72 if role=='link' else 1.52)-holes))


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
    assert len(anim['channels'])==4*len(dolls.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==100*len(dolls.SITES)
    groups = iter(tracks.values())
    for site in dolls.SITES:
        torso,lower,upper,tray = [next(groups) for _ in range(4)]
        assert 'rotation' not in tray
        assert np.ptp(2*np.arcsin(torso['rotation'][:,2]))==pytest.approx(.435,abs=.00004)
        assert np.ptp(tray['translation'][:,1])>1.51
        for y,link in [(0,lower),(1.2,upper)]:
            base = np.add(site,[0,y,0])
            np.testing.assert_allclose(link['origin'],base)
            q = link['rotation']
            a = 2*np.arctan2(q[:,2],q[:,3])
            dx,dy,_ = tray['origin']-site
            tip = base+np.column_stack([dx*np.cos(a)-dy*np.sin(a),dx*np.sin(a)+dy*np.cos(a),a*0])
            np.testing.assert_allclose(tip-tray['translation'],np.tile([0,y,0],(601,1)),atol=5e-6)


def test_export(tmp_path):
    assert builder('nagoya_rei') is dolls.members and len(dolls.SITES)==13
    path = tmp_path/'dolls.glb'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plates,'members',dolls.moving)
        plates.build(path)
    check(path)
