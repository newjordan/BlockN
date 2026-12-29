from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.kiso_fold import gate, lock, members, L
from core.architecture.timber_monuments import builder
from scripts import kiso_fold_plates as plates


def fit(head,washer,key):
    for x in (-.12,.12):
        for z in (-.12,.12):
            for mesh in (head,washer):
                for y in (.6,.74):
                    assert np.linalg.norm(mesh.vertices-[x,y,z],axis=1).min()<1e-8
        for z in (-.045,.045):
            for y in (.74,.84+.1*x):
                point = [x,y,z]
                assert np.linalg.norm(head.vertices-point,axis=1).min()<1e-8
                assert trimesh.proximity.closest_point_naive(key,[point])[1][0]<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    pieces = [m for _,m in lock()]
    fit(*pieces)
    pieces[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*pieces)


def test_stock():
    stock = [m for _,m in lock()]
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock)==pytest.approx(.8**2*.14+.24**2*.21+.82*.09*.1)


def test_palace():
    assert builder('kiso_fold') is members
    c = Counter(r for r,m in members())
    assert c['pintle']==c['kusabi']==c['elbow']==48
    assert c['column']==110 and c['tooth']==480 and c['log']==288
    assert c['ridge']==7


def test_fold(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',gate)
    path = tmp_path/'gate.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    def center(channel,role):
        parent = doc['nodes'][anim['channels'][channel]['target']['node']]
        for i in parent['children']:
            node = doc['nodes'][i]
            if '.'+role+'.' in node['name']:
                pos = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
                v = read(pos).reshape(-1,3)+node['matrix'][12:15]
                return (v.min(0)+v.max(0))/2
    q,r,t = [read(s['output']).reshape(129,-1) for s in anim['samplers']]
    def rotate(q,p):
        x,y,z = p
        sn,cs = 2*q[:,1]*q[:,3],1-2*q[:,1]**2
        return np.column_stack([cs*x+sn*z,np.full(129,y),cs*z-sn*x])
    pin = rotate(q,center(0,'pin'))
    bore = t+rotate(r,center(1,'elbow'))
    assert np.max(abs((pin-bore)[:,::2]))<1e-6
    tip = t+rotate(r,[L,0,0])
    assert np.max(abs(tip[:,2]))<1e-6
    assert tip[:,0].min()==pytest.approx(2*L*np.cos(1.25))
