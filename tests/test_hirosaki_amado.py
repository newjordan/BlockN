import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hirosaki_amado import hanger, members, motion, H, Z
from core.architecture.timber_monuments import builder
from scripts import hirosaki_amado_plates as plates


def fit(parts):
    axle,left,a,right,b,bush = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,drop,key in [(-1,left,a),(1,right,b)]:
        for y,z in product((-.12,.12),repeat=2):
            seat(bush,(s*.3,y,z))
            seat(drop,(s*.3,y,z))
            seat(drop,(s*.54,y,z))
            seat(axle,(s*.54,y,z))
            for x in (.54,.68+.15*z):
                for m in (key,axle):
                    seat(m,(s*x,y*.055/.12,z))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(6))
def test_damage(axis,part):
    parts = [m for r,m in hanger()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in hanger()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    disk = 24*np.sin(np.pi/24)*.2**2
    stock = 1.6*.24**2+2*.24*(1.1*.4-.24**2)+.6*(disk-.24**2)
    assert sum(m.volume for m in parts)==pytest.approx(stock+2*.14*.11*(.72-.24))


def test_keep():
    assert builder('hirosaki_amado') is members
    c = Counter(r for r,m in members())
    assert c['tusk']==c['drop']==38 and c['shutter']==228
    assert c['weight']==c['sheave']==19 and c['shinbashira']==2
    assert c['mat']==228 and c['snow']==c['kawara']>8000


def test_front(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'front.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==95
    tracks = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        assert acc['count']==577
        if ch['target']['path']!='translation':
            assert node['translation']==[0,H,Z]
            assert doc['nodes'][node['children'][0]]['translation']==[0,-H,-Z]
        tracks[node['name']] = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
    for i in range(19):
        lift = tracks[f'shutter_{i}'][:,1]
        assert lift.argmax()==180+12*i and np.isclose(lift.max(),2.4)
        assert np.array_equal(-lift,tracks[f'weight_{i}'][:,1])
        near = 3.1*tracks[f'haul_{i}'][:,1]
        far = .65*tracks[f'fall_{i}'][:,1]
        assert min(near)>.55 and min(far)>.55
        assert max(abs(near+far-3.75))<1e-6 and max(abs(near+lift-3.1))<1e-6
        q = tracks[f'sheave_{i}']
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,1:3].any()
        assert max(abs(np.arctan2(q[:,0],q[:,3])-lift))<1e-6
