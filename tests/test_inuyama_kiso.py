from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.inuyama_kiso import cheek, draw, members
from core.architecture.timber_monuments import builder
from scripts import inuyama_kiso_plates as plates


def fit(parts):
    housing,liner,drive,ret = parts
    for s in (-1,1):
        for z in (-.32,.32):
            for m,x,levels in [(housing,.25,(-.32,.52)),(liner,.25,(-.32,.32)),
                               (drive,.36,(.32,.42+s*.06)),(ret,.36,(.42+s*.06,.52))]:
                for y in levels:
                    assert np.linalg.norm(m.vertices-[s*x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in cheek()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in cheek()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    bore = 24*.205**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.5*(1.2*1.39-bore)+.22*.64*.2)


def test_route():
    assert builder('inuyama_kiso') is members
    c = Counter(r for r,m in members())
    assert c['sawbeam']==3 and c['iron']==10 and c['step']==12
    assert c['shoe']==320 and c['kawara']==14388

def test_closure(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',draw)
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
    assert len(node['children'])==32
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
    bushes = [points(n) for n in doc['nodes'] if '.liner.' in n.get('name','')]
    assert len(bushes)==2
    for b in bushes:
        assert b[:,0].min()>pin[:,0].min() and b[:,0].max()<pin[:,0].max()
        assert np.linalg.norm(b[:,1:],axis=1).min()*np.cos(np.pi/48)>np.linalg.norm(pin[:,1:],axis=1).max()
    for role in ('iron','toe'):
        pts = np.vstack([points(n) for n in moving if f'.{role}.' in n['name']])
        swing = np.exp(1j*angle[:,None])*(pts[:,1]+1j*pts[:,2])
        if role=='iron':
            assert swing.real.min()>-3.6 and swing.imag.min()>-4
            assert swing.real.min(1)[64]==pytest.approx(-3.3)
        else:
            assert swing.imag.max()<6.1 and swing.real.min()>=-2.76001
            assert abs(pts[:,1]+1j*pts[:,2]).max()<np.hypot(5.65,2.2)
            assert swing.real.max(1)[[0,64,128]]==pytest.approx([-2.2,5.32,-2.2])
