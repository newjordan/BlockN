from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.suzhou_silk import members, rocker, loom
from core.architecture.timber_monuments import builder
from scripts import suzhou_silk_plates as plates


def stock():
    return [m for r,m in rocker() if r in ('shaft','arm','peg')]


def fit(parts):
    shaft = parts[0]
    for s,arm,peg in zip((-1,1),parts[1::2],parts[2::2]):
        for d in (-1,1):
            for mesh,y in [(shaft,.18),(arm,.07),(peg,.24)]:
                for z in (-.024,.024):
                    point = [.8*s+.024*d,y,z]
                    assert np.linalg.norm(mesh.vertices-point,axis=1).min()<1e-9


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(part,axis):
    pieces = stock()
    fit(pieces)
    pieces[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(pieces)


def test_volume():
    pieces = stock()
    assert all(m.is_volume for m in pieces)
    blank = 2*.36**2+2*(.16*.14*(2.8-.36)+.048**2*.12)
    assert sum(m.volume for m in pieces)==pytest.approx(blank)


def test_exchange():
    assert builder('suzhou_silk') is members
    c = Counter(r for r,m in members())
    assert c['shaft']==99 and c['peg']==c['cap']==198
    assert c['king']==43 and c['column']==86
    assert c['rafter']==22*233


def test_shed(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',loom)
    path = tmp_path/'loom.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    def centers(channel,role):
        parent = doc['nodes'][anim['channels'][channel]['target']['node']]
        for i in parent['children']:
            node = doc['nodes'][i]
            if '.'+role+'.' in node['name']:
                pos = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
                v = read(pos).reshape(-1,3)+node['matrix'][12:15]
                yield (v.min(0)+v.max(0))/2
    q,front,back = [read(s['output']).reshape(129,-1) for s in anim['samplers']]
    assert q[:,0].max()==pytest.approx(np.sin(.16))
    assert np.max(abs(front+back))<1e-7
    wrists = list(centers(0,'wrist'))
    assert len(wrists)==4
    for i,delta in enumerate((front,back),1):
        eyes = list(centers(i,'eye'))
        assert len(eyes)==2
        for eye in eyes:
            x,y,z = min(wrists,key=lambda w:np.linalg.norm(w-eye))
            sn,cs = 2*q[:,0]*q[:,3],1-2*q[:,0]**2
            assert np.max(abs(delta+eye-np.column_stack([np.full(129,x),cs*y-sn*z,sn*y+cs*z])))<1e-6
