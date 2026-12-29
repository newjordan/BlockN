from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.kyoto_gozan import ladder, keeper, members, L
from core.architecture.timber_monuments import builder
from scripts import kyoto_gozan_plates as plates


def fit(flange,stub,left,right):
    def meets(point,*pieces):
        for m in pieces:
            assert trimesh.proximity.closest_point_naive(m,[point])[1][0]<1e-8
    for s in (-1,1):
        for d in (-1,1):
            for x in (1,1.14):
                meets([x,.12*s,.12*d],flange,stub)
            z = .12*s
            meets([1.14,.065*d,z],left,stub,flange)
            meets([1.28,.065*d,z],right,stub)
            meets([1.21+.09*z,.065*d,z],left,right,stub)
    for m,x in zip((flange,stub,left,right),(1,1,1.14,1.14+.07-.09*.46)):
        assert np.allclose(m.bounds[0],[x,-m.extents[1]/2,-m.extents[2]/2])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    pieces = [m for _,m in keeper()]
    fit(*pieces)
    pieces[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*pieces)


def test_stock():
    stock = [m for _,m in keeper()]
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock)==pytest.approx(.66**2*.14+.24**3+(.92-.24)*.13*.14)


def test_palace():
    assert builder('kyoto_gozan') is members
    c = Counter(r for r,m in members())
    assert c['cup']==c['axle']==35 and c['draw']==c['return']==70
    assert c['mast']==225 and c['rung']==1190 and c['flame']==175
    assert c['ridge']==5


def test_fold(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',ladder)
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
    q,r,t,u = [read(s['output']).reshape(129,-1) for s in anim['samplers']]
    def rotate(q,p):
        x,y,z = p
        sn,cs = 2*q[:,0]*q[:,3],1-2*q[:,0]**2
        return np.column_stack([np.full(129,x),cs*y-sn*z,sn*y+cs*z])
    axle = rotate(q,center(0,'axle'))
    wrist = t+rotate(r,center(1,'wrist'))
    cup = u+center(3,'cup')
    assert np.max(abs(axle-t))<1e-6
    assert np.max(abs(wrist-cup))<2e-6
    assert np.max(abs(cup[:,2]))<1e-6
    assert cup[:,1].min()==pytest.approx(2*L*np.cos(.68))
