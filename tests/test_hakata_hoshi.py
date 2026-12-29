import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.hakata_hoshi import journal, members, flotilla, drum, RADIUS, FLEET
from core.architecture.timber_monuments import builder
from scripts import hakata_hoshi_plates as plates


def fit(parts):
    for s,jaw in zip((-1,1),parts):
        for p in product((-.34,.34),(4,4.8),(0,s*.34)):
            assert np.linalg.norm(jaw.vertices-p,axis=1).min()<1e-8
        for x,pin in zip((-.9,.9),parts[2:]):
            for dx,dy in product((-.09,.09),repeat=2):
                for m,z in [(jaw,s*.65),(pin,s*.86)]:
                    p = [x+dx,4.4+dy*(1+.22*z),z]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in journal()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in journal()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((4*1.3-.68**2)*.8+2*.18**2*.42)
    for role,m in drum():
        r = np.linalg.norm(m.vertices[:,::2],axis=1)
        if role=='shaft':
            assert r.max()<.34
        elif role=='collar':
            assert r.max()>.34*np.sqrt(2) and r.min()==pytest.approx(.32)
            assert m.bounds[1,1]<4 or m.bounds[0,1]>=4.8-1e-9


def test_precinct():
    assert builder('hakata_hoshi') is members
    c = Counter(r for r,m in members())
    assert c['jaw']==c['pin']==c['collar']==24 and c['shaft']==12
    assert c['rib']==288 and c['kawara']==14560


def test_orbit(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',flotilla)
    path = tmp_path/'stars.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==13
    nodes = doc['nodes']
    orbit = nodes[anim['channels'][-1]['target']['node']]
    assert len(orbit['children'])==FLEET
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(865,4)
        a = np.linspace(0,np.pi,865)*(1 if i==12 else (-1)**i*5)
        assert np.allclose(q,np.column_stack([0*a,np.sin(a),0*a,np.cos(a)]))
        if i<12:
            n = ch['target']['node']
            assert n in nodes[orbit['children'][i]]['children']
            p = RADIUS*np.array([np.cos(i*np.pi/6),0,-np.sin(i*np.pi/6)])
            assert np.allclose(nodes[n]['translation'],p)
            offset = nodes[nodes[n]['children'][0]]
            assert np.allclose(offset['translation'],-p)
            assert len(offset['children'])==len(list(drum()))
    # Entire orbit, independent of drum phases: bounding discs clear every neighbour and beacon.
    reach = max(np.linalg.norm(m.vertices[:,::2]-[RADIUS,0],axis=1).max()
                for _,m in first_ship())
    assert reach<RADIUS*np.sin(np.pi/FLEET) and RADIUS-reach>17*np.sqrt(2)


def first_ship():
    stream = flotilla()
    yield next(stream)
    for role,m in stream:
        if role=='keel':
            break
        yield role,m
