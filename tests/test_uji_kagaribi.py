import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.uji_kagaribi import FLEET, HEIGHT, cranes, fork, members
from core.architecture.timber_monuments import builder
from scripts import uji_kagaribi_plates as plates


def fit(parts):
    for x,beam,peg in [(-.6,*parts[:2]),(.6,*parts[2:4])]:
        for dx,y,dz in product((-.06,.06),(-.14,.14),(-.06,.06)):
            for m in (beam,peg,parts[4]):
                assert np.linalg.norm(m.vertices-[x+dx,y,-6+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_shift(part,axis):
    parts = [m for r,m in fork()][:5]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in fork()][:5]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*.36*.56*6.32+1.24*.28*.36+2*.12**2*.2)


def test_precinct():
    assert builder('uji_kagaribi') is members
    c = Counter(r for r,m in members())
    assert c['hub']==c['pan']==c['axle']==21 and c['peg']==42
    assert c['cage']==420 and c['mat']==c['cushion']==128 and c['rib']==512


def test_luff(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',cranes)
    path = tmp_path/'fleet.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==42
    tracks = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        assert acc['count']==577
        tracks[node['name']] = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        if node['name'].startswith('jib'):
            x,z = FLEET[int(node['name'][3:])]
            assert node['translation']==[x,HEIGHT,z]
            sub = doc['nodes'][node['children'][0]]
            assert sub['translation']==[-x,-HEIGHT,-z] and len(sub['children'])==9
        else:
            assert len(node['children'])==47
    for i in range(21):
        q = tracks[f'jib{i}']
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,1:3].any()
        theta = 2*np.arctan2(q[:,0],q[:,3])
        dx,dy,dz = tracks[f'fire{i}'].T
        assert not dx.any() and np.allclose(dy,6*np.sin(theta),atol=1e-6)
        assert np.allclose(dz,6*(1-np.cos(theta)),atol=1e-6)
        assert np.ptp(dy)>2 and min(HEIGHT+dy-2.73)>.45
        assert np.allclose(dy,(-1)**i*tracks['fire0'][:,1])
