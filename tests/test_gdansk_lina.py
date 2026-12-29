import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.gdansk_lina import cradle, moving, members, LIFTS
from core.architecture.timber_monuments import builder
from scripts import gdansk_lina_plates as plates


def fit(parts,d):
    heel,lid,*keys = parts
    for s,key in zip((-1,1),keys):
        for m,r in ((heel,.32),(lid,.5),(key,.78)):
            for x,z in product((-r,r),(.73,.93)):
                for y in (.6,.81+s*d*x):
                    assert np.linalg.norm(m.vertices-[x,y,s*z],axis=1).min()<1e-7
    for m,s in ((heel,-1),(lid,1)):
        for x,z in product((-.5,.5),(-.46,.46)):
            assert np.linalg.norm(m.vertices-[x,s*.46,z],axis=1).min()<1e-7


@pytest.mark.parametrize('d',[.025,.08,.14])
def test_stock(d):
    parts = [m for _,m in cradle(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4.8-.92**2+2*.56*.21*.2)


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in cradle()]
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_export(tmp_path,monkeypatch):
    assert builder('gdansk_lina') is members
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
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
    moved = set()
    for i,x in enumerate(LIFTS):
        outputs = []
        for j,kind in enumerate(('rotation','scale','translation')):
            c = anim['channels'][3*i+j]
            assert c['target']['path']==kind
            node = doc['nodes'][c['target']['node']]
            assert node['translation']==[x,15,0]
            assert len(node['children'])==(482,1,77)[j]
            moved.update(node['children'])
            s = anim['samplers'][c['sampler']]
            np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,16,385))
            outputs.append(data(s['output']))
        q,scale,p = outputs
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        lift = -2*np.unwrap(np.arctan2(q[:,0],q[:,3]))
        assert lift.argmax()==156+24*i and lift.max()==pytest.approx(9)
        np.testing.assert_allclose(lift,p[:,1]-15,atol=3e-6)
        np.testing.assert_allclose(p[:,1]-12,15-12*scale[:,1],atol=2e-6)
    assert len(moved)==2240 and moved.isdisjoint(doc['scenes'][0]['nodes'])
