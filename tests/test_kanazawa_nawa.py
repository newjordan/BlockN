import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kanazawa_nawa import collar, lines, rigging, members
from core.architecture.timber_monuments import builder
from scripts import kanazawa_nawa_plates as plates


def fit(parts):
    for j,z in enumerate((-.47,.47)):
        bar = parts[2+j*3]
        for side,s in enumerate((-1,1)):
            pin = parts[3+j*3+side]
            for m,d in [(pin,.04),(parts[side],.08)]:
                for y,dz in product((18.78,18.94),(-d,d)):
                    for stock in (bar,m):
                        assert np.linalg.norm(stock.vertices-[s*.72,y,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('axis',range(3))
def test_shift(part,axis):
    parts = [m for r,m in collar()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in collar()][:8]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((1.44**2-.4**2)*.72+2*.56*.16**2+4*.1*.08*.39)


def test_palace():
    assert builder('kanazawa_nawa') is members
    c = Counter(r for r,m in members())
    assert c['cotter']==36 and c['jaw']==18 and c['silk']==105
    assert c['guide']==c['stay']==c['tail']==324


def test_payout(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',rigging)
    path = tmp_path/'ropes.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==648
    tracks = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        assert acc['count']==577
        tracks[node['name']] = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        assert ch['target']['path']=='scale'
        assert np.all(tracks[node['name']][:,:2]==1)
    endpoints = list(lines())
    parents = {i:n for n in doc['nodes'] for i in n.get('children',[])}
    for ch in anim['channels']:
        idx = ch['target']['node']
        node = doc['nodes'][idx]
        frame = np.array(parents[idx]['matrix']).reshape(4,4).T
        inner = doc['nodes'][node['children'][0]]
        assert np.allclose(frame@np.array(inner['matrix']).reshape(4,4).T,np.eye(4))
        eye,tip = endpoints[int(node['name'][4:])]
        axis = tip-eye if node['name'].startswith('stay') else np.array([0,-1,0])
        assert np.allclose(frame[:3,3],eye) and np.allclose(frame[:3,2],axis/np.linalg.norm(axis))
    for k,(eye,tip) in enumerate(endpoints):
        length = np.linalg.norm(tip-eye)
        stay = tracks[f'stay{k}'][:,2]*length
        tail = tracks[f'tail{k}'][:,2]
        assert np.allclose(stay+tail,length+1,rtol=0,atol=2e-6)
        assert min(stay)>1 and np.ptp(stay)>13 and max(tail)<eye[1]
        assert tail[0]==tail[-1]==1
