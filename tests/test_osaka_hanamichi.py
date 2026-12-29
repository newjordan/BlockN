import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.osaka_hanamichi import SITES, guide, moving, members
from core.architecture.timber_monuments import builder
from scripts import osaka_hanamichi_plates as plates


def fit(parts,f):
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
    tail,back,*sides = parts
    for s in (-1,1):
        jaw,gib,wall = sides[:3]
        sides = sides[3:]
        for x,y in product((0,.4),(0,3.8)):
            face = s*(.14+f*x/.4)
            corner(tail,x,max(.2,y),face)
            corner(jaw,x,y,face)
            for a,b,z in [(jaw,gib,.43+.08*y/3.8),(gib,wall,.57)]:
                for m in (a,b):
                    corner(m,x,y,s*z)
            corner(wall,x,y,s*.75)
            corner(back,.4,y,s*.75)
    assert sum(m.volume for m in parts)==pytest.approx(.65*1.5*3.8-.2*.4*(.28+f))


@pytest.mark.parametrize('i,d',list(product(range(8),range(3))))
def test_damage(i,d):
    parts = [m for _,m in guide()]
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.11)


@pytest.mark.parametrize('f',[.06,.11,.16])
def test_stock(f):
    parts = [m for _,m in guide(f)]
    fit(parts,f)
    assert all(m.is_volume and m.body_count==1 for m in parts)


def test_motion(tmp_path,monkeypatch):
    assert builder('osaka_hanamichi') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==20
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    waves = []
    for j,(x,z) in enumerate(SITES):
        c = anim['channels'][j]
        assert c['target']['path']=='translation'
        sampler = anim['samplers'][c['sampler']]
        t = data(sampler['input'])[:,0]
        np.testing.assert_allclose(t,np.linspace(0,12,577))
        v = data(sampler['output'])
        assert not v[:,[0,2]].any()
        lift = v[:,1]
        waves.append(lift)
        assert lift.min()==lift[0]==lift[-1]==0 and lift.max()==pytest.approx(2.4)
        parent = c['target']['node']
        assert parent in roots
        children = nodes[parent]['children']
        moved.update(children)
        for n,(a,b) in zip(children[:4],product((-1,1),(-1,1)),strict=True):
            node = nodes[n]
            assert node['name'].split('.')[1]=='tail'
            pos = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
            vertices = data(pos)+node['matrix'][12:15]
            np.testing.assert_allclose(vertices.mean(0),[x+a*2.8,2,z+b*1.95],atol=1e-6)
            assert (3.8-vertices[:,1].min()-lift).min()>=1.19999
    np.testing.assert_allclose(waves[::2],waves[::-2])
    assert np.all(np.diff(np.argmax(waves[1::2],axis=1))>0)
    assert len(moved)==20*(4+10+9+24+22) and moved.isdisjoint(roots)
