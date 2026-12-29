import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.himeji_maki import SITES, drum, moving, members, grate, tower
from core.architecture.timber_monuments import builder
from scripts import himeji_maki_plates as plates


def fit(parts,a):
    for m in parts:
        assert m.is_volume and m.body_count==1
    np.testing.assert_allclose(parts[0].bounds,[[-6,12-a,-a],[6,12+a,a]])
    for m,l,h in [(parts[1],-4,4),(parts[2],-5,-4),(parts[3],-5.3,-5),
                  (parts[5],4,5),(parts[6],5,5.3)]:
        for x,y,z in product((l,h),(-a,a),(-a,a)):
            assert np.linalg.norm(m.vertices-[x,12+y,z],axis=1).min()<1e-8
    for s,j,b in [(-1,4,8),(1,7,9)]:
        for m,r,ends in [(parts[j],.27,(6,7.4)),(parts[b],.28,(6.05,7.25))]:
            v = m.vertices-[0,12,0]
            np.testing.assert_allclose(np.sort(s*v[:,0])[[0,-1]],ends)
            ring = v[np.linalg.norm(v[:,1:],axis=1)<.5]
            ring = ring[np.linalg.norm(ring[:,1:],axis=1)>.01]
            assert len(ring)==64
            np.testing.assert_allclose(np.linalg.norm(ring[:,1:],axis=1),r)


def stock(a):
    return [m for _,m in drum(a)]+[m for r,m in tower() if r=='bearing']


@pytest.mark.parametrize('i,d',list(product(range(10),range(3))))
def test_damage(i,d):
    parts = stock(.32)
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.32)


@pytest.mark.parametrize('a',[.29,.32,.4])
def test_stock(a):
    fit(stock(a),a)


def test_halving():
    parts = [m for r,m in grate() if r!='stud']
    assert len(parts)==18 and all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((12*6+6*12.5)*.09-72*.027)


def test_motion(tmp_path,monkeypatch):
    assert builder('himeji_maki') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)

def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==25
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,(x,z) in enumerate(SITES):
        values = []
        for k,size in enumerate([8,90,24,2,2]):
            ch = anim['channels'][5*j+k]
            assert ch['target']['path']==('rotation','translation','translation','scale','scale')[k]
            n = ch['target']['node']
            assert n in roots
            children = nodes[n]['children']
            assert len(children)==size
            moved.update(children)
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,12,577))
            values.append(data(sampler['output']))
            if k in (0,3,4):
                assert nodes[n]['translation']==[x,12,z]
            if k>=3:
                for child in children:
                    rope = nodes[child]
                    pos = doc['meshes'][rope['mesh']]['primitives'][0]['attributes']['POSITION']
                    p = data(pos)+rope['matrix'][12:15]
                    np.testing.assert_allclose([p[:,1].min(),p[:,1].max()],[-6 if k==3 else -2,0],atol=1e-6)
                    assert abs(p[:,2].mean()-(-1 if k==3 else 1))<1e-6
        q,gate,weight,front,rear = values
        dy = gate[:,1]
        assert dy.min()==dy[0]==dy[-1]==0 and dy.max()==5
        np.testing.assert_allclose(2*np.arctan2(q[:,0],q[:,3]),dy,atol=5e-7)
        np.testing.assert_allclose(gate,-weight)
        np.testing.assert_allclose(12-6*front[:,1],6+dy,atol=1e-6)
        np.testing.assert_allclose(12-2*rear[:,1],10-dy,atol=1e-6)
    assert len(moved)==630 and moved.isdisjoint(roots)
