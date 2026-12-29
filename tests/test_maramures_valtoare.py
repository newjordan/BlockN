from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.maramures_valtoare import saddle, wheel, STATIONS
from core.architecture.timber_monuments import builder


def check(parts,p):
    for i,(_,m) in enumerate(parts):
        ends = [(-.94,0),(0,.94),(-.94,1.15),(-.94,1.15)][i]
        for d in ((-1,1) if i<2 else (2*i-5,)):
            for a,b,y in product((-p,p),(-p,p),ends):
                assert np.linalg.norm(m.vertices-[d+a,y,b],axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_shift(i,d):
    parts = list(saddle())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.1)


@pytest.mark.parametrize('p',[.06,.1,.14])
def test_split(p):
    parts = list(saddle(p))
    check(parts,p)
    for i,(_,m) in enumerate(parts):
        assert m.is_volume and m.body_count==1
        stock = (3.2-8*p*p)*.94-6*.46**2*np.sin(np.pi/12)
        assert m.volume==pytest.approx(stock if i<2 else 4*p*p*2.09)


def test_clearance():
    axle,*rest = list(wheel())
    assert np.linalg.norm(axle[1].vertices[:,:2],axis=1).max()<.46*np.cos(np.pi/24)
    for _,m in rest:
        assert abs(m.vertices[:,2]).max()<2.65-.5
    c = Counter(r for r,m in builder('maramures_valtoare')())
    assert c['drift']==20 and c['paddle']==160 and c['rack']==25
    assert c['cream']+c['red']+c['indigo']==5400


def test_motion(tmp_path,monkeypatch):
    from scripts import maramures_valtoare_plates as plates
    def rotors():
        for pivot in STATIONS:
            for r,m in wheel():
                yield r,m.apply_translation(pivot)
    monkeypatch.setattr(plates,'members',rotors)
    path = tmp_path/'race.glb'
    plates.build(path)
    data = path.read_bytes()
    end = 20+struct.unpack_from('<I',data,12)[0]
    doc = json.loads(data[20:end])
    anim = doc['animations'][0]
    assert len(anim['channels'])==5
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert tuple(node['translation'])==STATIONS[i] and len(node['children'])==131
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        offset = doc['bufferViews'][acc['bufferView']]['byteOffset']
        q = np.frombuffer(data,'<f4',4*acc['count'],end+8+offset).reshape(-1,4)
        a = np.linspace(0,np.pi*(i+2),577)
        np.testing.assert_allclose(q,np.column_stack([0*a,0*a,np.sin(a),np.cos(a)]),atol=1e-6)
