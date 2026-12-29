from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.otsu_matsuri import lock, bridge, members
from core.architecture.timber_monuments import builder
from scripts import otsu_matsuri_plates as plates


def fit(tang,cheek,key):
    def edge(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for y in (-.18,.18):
        for s in (-1,1):
            for m in (tang,cheek):
                for x in (1.4,1.9):
                    edge(m,[x,y,s*.18])
            for m in (tang,key):
                for x in (1.9,2.1+.1*y):
                    edge(m,[x,y,s*.09])


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in lock()]
    fit(*parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*parts)


def test_stock():
    parts = [m for _,m in lock()]
    assert all(m.is_volume for m in parts)
    extra = .18*(1.13*(.2+.0045)-.36*.2)
    assert sum(m.volume for m in parts)==pytest.approx(.5*1.36*.96+.42*.36**2+extra)


def test_houses():
    assert builder('otsu_matsuri') is members
    c = Counter(r for r,m in members())
    assert c['ridge']==7 and c['mast']==140 and c['lamp']==336
    assert c['kusabi']==42 and c['wrist']==21 and c['tread']==630
    assert c['hijiki']==588


def test_upright(tmp_path,monkeypatch):
    def pair():
        for x in (-6,0):
            for role,m in bridge('jade'):
                yield role,m.apply_translation([x,19,-10])
    monkeypatch.setattr(plates,'members',pair)
    path = tmp_path/'pair.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    assert len(anim['channels'])==4
    for i,ch in enumerate(anim['channels']):
        idx = ch['target']['node']
        node = doc['nodes'][idx]
        sampler = anim['samplers'][ch['sampler']]
        q = read(sampler['output']).reshape(193,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(193))
        assert not q[:,1:3].any()
        angle = 2*np.arctan2(q[:,0],q[:,3])
        if not i%2:
            wrist = idx
            tilt = angle
            assert node['translation']==pytest.approx([0,0,-8.26])
            continue
        assert wrist in node['children'] and wrist not in doc['scenes'][0]['nodes']
        assert node['translation']==pytest.approx([6*(i//2)-6,19,-10])
        assert angle+tilt==pytest.approx(np.zeros(193),abs=1e-7)
        assert angle.max()>.9 and angle.min()==0
        # Reconstruct pin / paired socket centres from instanced local vertices.
        def centers(group,role):
            for j in group['children']:
                n = doc['nodes'][j]
                if f'.{role}.' in n.get('name',''):
                    prim = doc['meshes'][n['mesh']]['primitives'][0]
                    pts = read(prim['attributes']['POSITION']).reshape(-1,3)+n['matrix'][12:15]
                    yield (pts.min(0)+pts.max(0))/2
        pin, = centers(doc['nodes'][wrist],'wrist')
        sockets = list(centers(node,'socket'))
        assert len(sockets)==2
        for socket in sockets:
            error = (complex(*socket[1:])+8.26j)*np.exp(1j*angle)-complex(*pin[1:])
            assert abs(error).max()<1e-6
