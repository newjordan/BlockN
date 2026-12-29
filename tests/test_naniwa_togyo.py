from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.naniwa_togyo import frame, bridge, members, PITCH
from core.architecture.timber_monuments import builder
from scripts import naniwa_togyo_plates as plates


def fit(parts):
    floor,left,a,right,b = parts
    for s,post,key in [(-1,left,a),(1,right,b)]:
        for y in (.1,.5):
            for z in (-.18,.18):
                for x in (3.6,4.1):
                    for m in (floor,post):
                        assert np.linalg.norm(m.vertices-[s*x,y,z],axis=1).min()<1e-8
            for z in (-.1,.1):
                for x in (4.1,4.32+.13*(y-.3)):
                    assert np.linalg.norm(floor.vertices-[s*x,y,z],axis=1).min()<1e-8
        for y in (.01,.81):
            for z in (-.1,.1):
                for x in (4.1,4.32+.13*(y-.3)):
                    assert np.linalg.norm(key.vertices-[s*x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in frame()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in frame()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    tongue = .4*(.36*.93-.2*.22)
    post = .5*(2.48*.7-.36*.4)
    wedge = .2*.8*(.22+.13*.11)
    assert sum(m.volume for m in parts)==pytest.approx(7.2*.6*.6+2*(tongue+post+wedge))


def test_fleet():
    assert builder('naniwa_togyo') is members
    c = Counter(r for r,m in members())
    assert c['floor']==153 and c['tusk']==306 and c['futtock']==306
    assert c['trunnion']==6 and c['chochin']==494 and c['sorin']==9


def test_closure(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',bridge)
    path = tmp_path/'hinge.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    ch, = anim['channels']
    node = doc['nodes'][ch['target']['node']]
    assert len(node['children'])==26
    sampler = anim['samplers'][ch['sampler']]
    q = read(sampler['output']).reshape(129,4)
    assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
    assert not q[:,1:3].any()
    angle = 2*np.arctan2(q[:,0],q[:,3])
    def points(n):
        prim = doc['meshes'][n['mesh']]['primitives'][0]
        return read(prim['attributes']['POSITION']).reshape(-1,3)+n['matrix'][12:15]
    moving = [doc['nodes'][i] for i in node['children']]
    pin = points(moving[0])
    bushes = [points(n) for n in doc['nodes'] if '.bush.' in n.get('name','')]
    pivot = np.array(node['translation'])
    assert pivot==pytest.approx([0,2.84,-9.5])
    bushes = [b-pivot for b in bushes]
    assert len(bushes)==2
    for b in bushes:
        assert b[:,0].min()>pin[:,0].min() and b[:,0].max()<pin[:,0].max()
        assert np.linalg.norm(b[:,1:],axis=1).min()*np.cos(np.pi/48)>np.linalg.norm(pin[:,1:],axis=1).max()
    pts = np.vstack(list(map(points,moving)))
    sweep = np.exp(1j*angle[:,None])*(pts[:,1]+1j*pts[:,2])
    assert sweep.imag.max()<.5 and sweep.real.min()>-.84
    assert sweep.real.max(1)[[0,64,128]]==pytest.approx([.32,5.46,.32])
    gap = PITCH-9+pivot[2]+sweep.imag.min(1)
    assert gap.min()>.006 and gap[0]==pytest.approx(.01,abs=1e-6)
    assert sweep.real[0].max()+pivot[1]>3
    assert points(moving[-1])[:,1].max()+pivot[1]==pytest.approx(3)
