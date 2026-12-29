import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.chichibu_kasa import SITES, mast, moving, members
from core.architecture.timber_monuments import builder
from scripts import chichibu_kasa_plates as plates


def fit(parts,p):
    case,slide,long,staff,short = parts
    for m,r,b,h in [(case,.55,2.18,8),(slide,.4,3,9),(staff,.25,4,10)]:
        np.testing.assert_allclose(m.bounds,[[-r,b,-r],[r,h,r]])
    for mesh,half,y,axis,bores in [(long,.68,3.5,0,[(case,.55,.405,3),(slide,.4,.255,0)]),
                                   (short,.4,5,2,[(slide,.4,.255,3),(staff,.25,.25,0)])]:
        extent = np.full(3,p)
        extent[axis] = half
        np.testing.assert_allclose(mesh.bounds,np.array([-extent,extent])+[0,y,0])
        for stock,a,b,travel in bores:
            for r,s,t,u in product((a,b),(-1,1),(-1,1),(-1,1)):
                pt = [r*s,y+p*t+(travel if t>0 else 0),p*u]
                if axis==2:
                    pt.reverse()
                assert np.linalg.norm(stock.vertices-pt,axis=1).min()<1e-9
    slot = .29*2*p*(3+2*p)
    assert case.volume==pytest.approx(5.82*(1.1**2-.81**2)-slot)
    assert slide.volume==pytest.approx(6*(.8**2-.51**2)-slot-.29*4*p*p)
    assert staff.volume==pytest.approx(1.5-.5*4*p*p)
    assert long.volume+short.volume==pytest.approx(2.16*4*p*p)


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in mast()]
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.07)


@pytest.mark.parametrize('p',[.05,.07,.09])
def test_stock(p):
    parts = [m for _,m in mast(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)


def test_motion(tmp_path,monkeypatch):
    assert builder('chichibu_kasa') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==22
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,site in enumerate(SITES):
        lifts = []
        for k in (0,1):
            c = anim['channels'][2*j+k]
            assert c['target']['path']=='translation'
            sampler = anim['samplers'][c['sampler']]
            t = data(sampler['input'])[:,0]
            np.testing.assert_allclose(t,np.linspace(0,10,481))
            v = data(sampler['output'])
            assert not v[:,[0,2]].any()
            lift = v[:,1]
            assert lift.min()==lift[0]==lift[-1]==0 and lift.max()==3
            lifts.append(lift)
            n = c['target']['node']
            children = nodes[n]['children']
            if k==0:
                assert n in roots and len(children)==3
                child = children[-1]
                children = children[:-1]
            else:
                assert child==n and n not in roots and len(children)==484
            moved.update(children)
            dog = nodes[children[1]]
            assert dog['name'].split('.')[1]==('shortdog' if k else 'longdog')
            pos = doc['meshes'][dog['mesh']]['primitives'][0]['attributes']['POSITION']
            vertices = data(pos)+dog['matrix'][12:15]
            np.testing.assert_allclose(vertices.mean(0)[[0,2]],site,atol=1e-6)
            y = vertices[:,1]
            base = 5 if k else 3.5
            np.testing.assert_allclose([y.min(),y.max()],[base-.07,base+.07])
            assert np.all(y.min()+lift>=base-.070001) and np.all(y.max()+lift<=base+3.070001)
        assert (lifts[0]+lifts[1]).max()==6
        assert np.all(lifts[1]<=lifts[0])
    assert len(moved)==5346 and moved.isdisjoint(roots)
