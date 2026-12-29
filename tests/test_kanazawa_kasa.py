import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kanazawa_kasa import crown, lines, members, moving
from core.architecture.timber_monuments import builder
from scripts import kanazawa_kasa_plates as plates


def fit(parts,w):
    fork,head,left,right,wheel = parts
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for a,b,c in product((-1,1),repeat=3):
        at(fork,[a*w,-.42,c*.44])
        at(head,[a*w,b*.42,c*.95])
        for pin,z in ((left,-.24),(right,.24)):
            at(fork,[a*w,b*.12,z+c*.07])
            at(head,[a*w,b*.12,z+c*.07])
            at(pin,[a*.56,b*.12,z+c*.07])
    np.testing.assert_allclose(wheel.bounds,[[-1.12,.42,-1.12],[1.12,.68,1.12]])


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in crown()]
    fit(parts,.2)
    parts[part].apply_translation(np.eye(3)[axis]*.035)
    with pytest.raises(AssertionError):
        fit(parts,.2)


@pytest.mark.parametrize('w',[.14,.2,.26])
def test_stock(w):
    parts = [m for _,m in crown(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(
        .88**2*2.02+2*w*(1.9-.88)*.84+2*(1.12-.88)*.24*.14)


def test_export(tmp_path,monkeypatch):
    assert builder('kanazawa_kasa') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==384
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1)
    moved = set()
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    for j,(p,q,t,r) in enumerate(lines()):
        theta = np.arctan2(6,13)
        tip = np.tile(p,(289,1))
        for k in range(2):
            c = anim['channels'][2*j+k]
            assert c['target']['path']=='rotation'
            idx = c['target']['node']
            assert idx in (node['children'] if k else roots)
            node = nodes[idx]
            np.testing.assert_allclose(node['translation'],q-p if k else p)
            moved.update(n for n in node['children'] if 'mesh' in nodes[n])
            s = anim['samplers'][c['sampler']]
            np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,12,289))
            quat = data(s['output'])
            np.testing.assert_allclose(np.linalg.norm(quat,axis=1),1,atol=1e-6)
            np.testing.assert_allclose(quat,quat[::-1],atol=1e-6)
            axis = np.array([-r[2],0,r[0]])
            np.testing.assert_allclose(np.cross(quat[:,:3],axis),0,atol=1e-7)
            theta = theta+2*np.arctan2(quat[:,:3]@axis,quat[:,3])
            tip += np.sqrt(205)/2*(np.sin(theta[:,None])*r-np.cos(theta[:,None])*[0,1,0])
        np.testing.assert_allclose(tip[:,1],5,atol=1e-6)
        np.testing.assert_allclose(tip[0],t,atol=1e-6)
        reach = (tip-p)@r
        np.testing.assert_allclose([reach.min(),reach.max()],[.4,6],atol=1e-6)
    assert len(moved)==576 and moved.isdisjoint(roots)
