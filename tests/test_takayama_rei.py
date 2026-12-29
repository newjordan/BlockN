import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.takayama_rei import SITES, NECK, clevis, members, moving, torso
from core.architecture.timber_monuments import builder
from scripts import takayama_rei_plates as plates


def fit(parts,w):
    sole,left,right,pin,bush = parts
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for a,b,c in product((-1,1),repeat=3):
        for lug,x in ((left,-.42),(right,.42)):
            at(sole,[x+a*.1,-1.17+b*.23,c*w])
            at(lug,[x+a*.1,-1.22+b*.28,c*w])
            at(lug,[x+a*.1,b*.1,c*.1])
        at(pin,[a*.62,b*.1,c*.1])
        at(bush,[a*.31,b*.1,c*.1])


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_damage(part,axis):
    parts = [m for r,m in clevis()]
    fit(parts,.21)
    parts[part].apply_translation(np.eye(3)[axis]*.035)
    with pytest.raises(AssertionError):
        fit(parts,.21)


@pytest.mark.parametrize('w',[.16,.21,.27])
def test_stock(w):
    parts = [m for r,m in clevis(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(
        1.34*.46*.9+2*.2*(1.28*.78+.1*2*w)+(1.24-.4)*.04)
    rocker = next(torso(0))[1]
    assert np.linalg.norm(rocker.vertices[:,1:],axis=1).min()*np.cos(np.pi/48)>.18
    np.testing.assert_allclose(rocker.bounds[:,0]+.78,[-.28,.28])


def test_export(tmp_path,monkeypatch):
    assert builder('takayama_rei') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==14
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(241,-1)
    moved = set()
    for j,c in enumerate(anim['channels']):
        i,k = divmod(j,2)
        assert c['target']['path']=='rotation'
        idx = c['target']['node']
        if not k:
            assert idx in doc['scenes'][0]['nodes']
            angle = 0
        else:
            assert idx in node['children']
        node = doc['nodes'][idx]
        assert node['translation']==([0,NECK,0] if k else list(SITES[i]))
        moved.update(n for n in node['children'] if 'mesh' in doc['nodes'][n])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,10,241))
        q = data(s['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        np.testing.assert_allclose(q,q[::-1],atol=1e-6)
        angle = angle+2*np.arctan2(q[:,0],q[:,3])
        np.testing.assert_allclose(q[:,1:3],0)
        np.testing.assert_allclose(np.rad2deg(angle.min()),-62 if k else -44,atol=1e-5)
        if k:
            # Topknot sweeps toward the audience while remaining above the waist.
            height = NECK*np.cos(waist)+3.12*np.cos(angle)-.23*np.sin(angle)
            reach = NECK*np.sin(waist)+3.12*np.sin(angle)+.23*np.cos(angle)
            assert height.min()>4 and reach.min()<-5
        else:
            waist = angle
    assert len(moved)==len(list(moving())) and moved.isdisjoint(doc['scenes'][0]['nodes'])
    print(len(moved),'moving solids')
