import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.nagoya_chahakobi import wheels, moving, SITES, members
from core.architecture.timber_monuments import builder
from scripts import nagoya_chahakobi_plates as plates


def fit(parts,p):
    np.testing.assert_allclose(parts[0].bounds,[[-.9,-.15,-.15],[.9,.15,.15]])
    for s,i in [(-1,1),(1,4)]:
        drive,wheel,key = parts[i:i+3]
        for m,a,b,h,d in [(drive,.9,1.3,.1,.1),(wheel,.9,1.14,.5,.5),(key,1.14,1.14+p,.29,p/2)]:
            lo,hi = sorted([s*a,s*b])
            np.testing.assert_allclose(m.bounds,[[lo,-h,-d],[hi,h,d]])
        x,y,z = drive.vertices.T
        hole = (abs(z)<.099)&(abs(x)>.901)&(abs(x)<1.299)
        np.testing.assert_allclose(np.maximum(abs(s*x[hole]-1.14-p/2),abs(z[hole])),p/2)
        assert hole.sum()==96
        bore = np.max(abs(wheel.vertices[:,1:]),axis=1)
        np.testing.assert_allclose(bore[bore<.2],.1)


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_damage(i,d):
    parts = [m for _,m in wheels()]
    fit(parts,.08)
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('p',[.06,.08,.1])
def test_stock(p):
    parts = [m for _,m in wheels(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[1].volume==pytest.approx(.2*(.08-p*p))
    assert parts[2].volume==pytest.approx(.24*(12*np.sin(np.pi/48)-.04))
    assert parts[3].volume==pytest.approx(.58*p*p)


def test_motion(tmp_path,monkeypatch):
    assert builder('nagoya_chahakobi') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==45
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        n = c['target']['node']
        node = nodes[n]
        sampler = anim['samplers'][c['sampler']]
        a = data(sampler['output'])
        assert len(a)==481
        if j%3==0:
            assert n in roots and c['target']['path']=='translation'
            children = node['children']
            moved.update(children[:-2])
            site = SITES[j//3]
            np.testing.assert_allclose(a[[0,240,480]],[site,np.add(site,[0,0,-7]),site])
            travel = a[:,2]-site[2]
        else:
            assert n==children[-2+(j%3-1)] and c['target']['path']=='rotation'
            assert len(node['children'])==7
            moved.update(node['children'])
            np.testing.assert_allclose(a[:,1:3],0)
            np.testing.assert_allclose(np.linalg.norm(a,axis=1),1,atol=1e-7)
            angle = 2*np.unwrap(np.arctan2(a[:,0],a[:,3]))
            np.testing.assert_allclose(.5*angle,travel,atol=1.2e-6)
            for k in (2,5):
                wheel = nodes[node['children'][k]]
                pos = doc['meshes'][wheel['mesh']]['primitives'][0]['attributes']['POSITION']
                _,y,z = (data(pos)+wheel['matrix'][12:15]).T
                bottom = (np.cos(angle[:,None])*y-np.sin(angle[:,None])*z).min(axis=1)
                assert np.max(abs(bottom+.5))<.00027
    assert len(moved)==795 and moved.isdisjoint(roots)
