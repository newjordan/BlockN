import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.naruto_shio import guide, bogie, ship, members
from core.architecture.timber_monuments import builder
from scripts import naruto_shio_plates as plates


def fit(parts,p):
    for m,ends in zip(parts,[.25,.55,.84]):
        for v in product((-p,p),(1.5-p,1.5+p),(-ends,ends)):
            assert np.linalg.norm(m.vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in bogie()]
    fit(parts,.09)
    parts[part].apply_translation(.025*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.09)


@pytest.mark.parametrize('p',[.06,.09,.13])
def test_stock(p):
    parts = [m for r,m in bogie(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*(1.1*.4+.5*.6+1.1*.6)+.9*.5*.2+.58*(2*p)**2)
    assert guide().volume==pytest.approx(26*(1.6-.4*(1.1+.5)))


def test_sweep():
    assert builder('naruto_shio') is members
    for role,m in ship(0):
        x,y,z = m.vertices.T
        assert np.max(np.hypot(x+26,z))<32
        assert np.all(abs(z)*np.sqrt(3)<14+x)
        if role!='shoe':
            assert min(y)>1
        else:
            assert min(x)+14>4 and max(x)+26<30
            assert np.all(abs(z)<=np.where(y>.6,.25,.55))


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',lambda: (pair for i in range(6) for pair in [('guide',guide()),*bogie()]))
    path = tmp_path/'fleet.glb'
    plates.build(path)
    check(path,3)


def check(path,count):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==7
    a = np.linspace(0,np.pi,1153)
    rotor = anim['channels'][-1]['target']['node']
    assert rotor in doc['scenes'][0]['nodes']
    for i,ch in enumerate(anim['channels']):
        n = ch['target']['node']
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(len(a),-1)
        if i<6:
            assert n in doc['nodes'][rotor]['children']
            assert len(doc['nodes'][n]['children'])==count
            assert ch['target']['path']=='translation'
            b = i*np.pi/3
            assert np.allclose(q,-12*np.sin(a[:,None])**2*[np.cos(b),0,-np.sin(b)])
        else:
            assert ch['target']['path']=='rotation'
            assert np.allclose(q,np.column_stack([0*a,np.sin(a),0*a,np.cos(a)]))
