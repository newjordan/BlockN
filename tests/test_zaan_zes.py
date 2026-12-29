import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.zaan_zes import splice, moving, members
from core.architecture.timber_monuments import builder
from scripts.zaan_zes_plates import build


def fit(parts,slope):
    fork,tongue,*keys = parts
    for m in parts:
        assert m.is_volume and m.body_count==1
    assert fork.volume+ tongue.volume == pytest.approx(.6*.4*4.3-2*.2*.16*.4)
    for y,s,key in zip((2,2.84),(1,-1),keys):
        assert key.volume==pytest.approx(.2*.16*.72)
        for m,zs in [(fork,(-.2,-.08,.08,.2)),(tongue,(-.08,.08)),(key,(-.36,.36))]:
            for x,z,b in product((-.1,.1),zs,(0,1)):
                p = [x,y+b*(.16+s*slope*z),z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in splice()]
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('slope',[.05,.12,.16])
def test_stock(slope):
    fit([m for _,m in splice(slope)],slope)


def test_drive(tmp_path):
    assert builder('zaan_zes') is members
    path = tmp_path/'drive.glb'
    build(path,moving)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==26
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    tracks = {}
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for channel in anim['channels']:
        target = channel['target']
        assert target['node'] in roots
        node = doc['nodes'][target['node']]
        moved.update(node['children'])
        sampler = anim['samplers'][channel['sampler']]
        np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,12,721))
        v = data(sampler['output'])
        np.testing.assert_allclose(v[0],node[target['path']])
        tracks[node['name'],target['path']] = v
    assert len(moved)==5144 and moved.isdisjoint(roots)
    def angle(name):
        q = tracks[name,'rotation']
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
        assert not q[:,:2].any()
        return np.unwrap(2*np.arctan2(q[:,2],q[:,3]))
    for x in (-23,23):
        wind = angle(f'sails:{x}:0')
        assert wind[-1]-wind[0]==pytest.approx(np.sign(x)*2*np.pi)
        for z in (-4,0,4):
            a = angle(f'wheel:{x}:{z}')
            np.testing.assert_allclose(a,2*wind+z*np.pi/6,atol=4e-7)
            b = angle(f'link:{x}:{z}')
            gate = tracks[f'gate:{x}:{z}','translation']
            np.testing.assert_array_equal(gate,tracks[f'link:{x}:{z}','translation'])
            assert (gate[:,0]==x).all() and (gate[:,2]==z).all()
            assert np.ptp(gate[:,1])==pytest.approx(2,abs=.0001)
            np.testing.assert_allclose(-5*np.sin(b),np.cos(a),atol=3e-7)
            np.testing.assert_allclose(gate[:,1]+5*np.cos(b),13+np.sin(a),atol=1e-6,rtol=0)
