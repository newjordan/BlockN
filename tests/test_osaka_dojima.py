import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.osaka_dojima import CENTERS, fulcrum, indicator, members, moving
from core.architecture.timber_monuments import builder
from scripts import osaka_dojima_plates as plates


def fit(parts,w):
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,s in enumerate((-1,1)):
        x = 2.3*s
        post,pin = parts[2*i:2*i+2]
        for a,b,c in product((-1,1),repeat=3):
            at(post,[x+a*.42,b*.16,c*.16])
            for m in (post,parts[4]):
                at(m,[x+a*w,b*.16,c*w])
            at(pin,[x+a*w,.94 if b>0 else -.68,c*w])
            at(post,[x+a*w,.74 if b>0 else -.68,c*w])


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_damage(part,axis):
    parts = [m for r,m in fulcrum()][:5]
    fit(parts,.075)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('w',[.06,.075,.09])
def test_stock(w):
    parts = [m for r,m in fulcrum(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:5])==pytest.approx(
        2*.84**2*6.24+(5.7-2*.84)*.32**2+2*.2*(2*w)**2)
    drum,*faces = [m for r,m in indicator(0)]
    assert np.linalg.norm(drum.vertices[:,1:],axis=1).min()*np.cos(np.pi/48)>.28
    for m in faces:
        assert abs(m.vertices[:,0]).max()<2.3-.42
        assert np.linalg.norm(m.vertices[:,1:],axis=1).max()<3


def test_export(tmp_path,monkeypatch):
    assert builder('osaka_dojima') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==12
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(241,-1)
    moved = set()
    for i,x in enumerate(CENTERS):
        c = anim['channels'][i]
        assert c['target']['path']=='rotation'
        node = doc['nodes'][c['target']['node']]
        assert node['translation']==[x,5.5,0] and len(node['children'])==71
        moved.update(node['children'])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,10,241))
        q = data(s['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        assert not q[:,1:3].any()
        np.testing.assert_allclose(q,q[::-1],atol=1e-6)
        assert np.flatnonzero(q[:,0]>0)[0]==1+18*(i//3)+6*(2-i%3)
        assert (q[90:151,0]==1).all() and (np.diff(q[:121,0])>=0).all()
    assert len(moved)==852 and moved.isdisjoint(doc['scenes'][0]['nodes'])
