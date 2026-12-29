import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hida_seri import arm, members, floats, BAYS, REST
from core.architecture.timber_monuments import builder
from scripts import hida_seri_plates as plates


def fit(parts,p):
    for x,m in zip((-2,0,2),parts[1:],strict=True):
        for v in product((x-p,x+p),(-p,p),(-.09,.09)):
            for piece in (parts[0],m):
                assert np.linalg.norm(piece.vertices-v,axis=1).min()<1e-8
        assert np.hypot(*(m.vertices[:,:2]-[x,0]).T).min()==pytest.approx(.083)


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in arm()]
    fit(parts,.115)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.115)


@pytest.mark.parametrize('p',[.105,.115,.14])
def test_stock(p):
    parts = [m for _,m in arm(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    bore = 24*.083**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.18*(4.48*.4-3*bore))


def test_treasury():
    assert builder('hida_seri') is members
    c = Counter(r for r,m in members())
    assert (c['arm'],c['bush'],c['peg'],c['stage'],c['mask'])==(40,120,40,5,15)
    assert c['kawara']>15000


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',floats)
    path = tmp_path/'sample.glb'
    plates.build(path)
    check(path)


def check(path):
    import trimesh
    scene = trimesh.load_scene(path,process=False)
    names = sorted(scene.graph.nodes_geometry,key=lambda n:int(n.split(".")[-1]))
    start = next(i for i,n in enumerate(names) if ".arm." in n)
    for n,(_,m) in zip(names[start:],floats(),strict=True):
        t,k = scene.graph[n]
        np.testing.assert_allclose(trimesh.transform_points(scene.geometry[k].vertices,t),m.vertices,atol=1e-6)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==125
    moved = set()
    def read(i):
        target = anim['channels'][i]['target']
        node = doc['nodes'][target['node']]
        moved.update(node['children'])
        acc = doc['accessors'][anim['samplers'][i]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        data = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(241,-1)
        np.testing.assert_allclose(data[[0,-1]],np.tile(node[target['path']],(2,1)),atol=2e-6)
        return data
    for i,x in enumerate(BAYS):
        base = 25*i
        axles = np.stack([read(base+j)[:,:2] for j in range(16,24)])
        stage = read(base+24)
        assert np.ptp(stage[:,1]) == pytest.approx(8*(np.sin(1)-np.sin(REST)),abs=2e-6)
        np.testing.assert_allclose(stage[:,1],axles[-1,:,1],atol=1e-6)
        for j in range(8):
            pos,q = read(base+2*j),read(base+2*j+1)
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            v = 2*np.column_stack([1-2*q[:,2]**2,2*q[:,2]*q[:,3]])
            for t in (-1,0,1):
                error = np.linalg.norm(axles-pos[:,:2]-t*v,axis=2).min(0)
                assert error.max()<4e-6
    assert len(moved)==sum(1 for _ in floats())
