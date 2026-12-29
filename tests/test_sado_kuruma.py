import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.sado_kuruma import spindle, moving, members, BAYS, STEP, pins
from core.architecture.timber_monuments import builder
from scripts import sado_kuruma_plates as plates


def fit(parts,w):
    shaft,hub,*keys = parts
    for s,key in zip((-1,1),keys):
        for x,y,z in product((.8,1),(-w,w),(-1,1)):
            for m,r in ((shaft,.32),(key,.9)):
                assert np.linalg.norm(m.vertices-[s*x,y,z*r],axis=1).min()<1e-7
        for y,z in product((-.32,.32),repeat=2):
            for m in (hub,shaft):
                assert np.linalg.norm(m.vertices-[.8*s,y,z],axis=1).min()<1e-7


@pytest.mark.parametrize('w',[.08,.13,.2])
def test_stock(w):
    parts = [m for _,m in spindle(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4.4*.64**2+1.6*1.36**2+.8*w*1.16)


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in spindle()]
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.13)


def test_export(tmp_path,monkeypatch):
    assert builder('sado_kuruma') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==440
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(505,-1)
    moved = set()
    time = np.linspace(0,21,505)
    for i,x in enumerate(BAYS):
        positions,angles = [],[]
        for j in range(44):
            for k,kind in enumerate(('translation','rotation')):
                c = anim['channels'][88*i+2*j+k]
                assert c['target']['path']==kind
                node = doc['nodes'][c['target']['node']]
                assert len(node['children'])==(56 if j<2 else 24)
                moved.update(node['children'])
                s = anim['samplers'][c['sampler']]
                np.testing.assert_allclose(data(s['input'])[:,0],time)
                v = data(s['output']).astype(float)
                if k:
                    np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=1e-6)
                    angles.append(2*np.unwrap(np.arctan2(v[:,0],v[:,3])))
                else:
                    assert np.all(v[:,0]==x)
                    positions.append(v[:,1:])
        for a in angles[:2]:
            np.testing.assert_allclose(a,-2*time*STEP,atol=1e-6)
        p = np.array(positions[2:])
        d = np.roll(p,-1,axis=0)-p
        np.testing.assert_allclose(p[:,0],p[:,-1],atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(d,axis=2),1.2,atol=3e-6)
        heading = np.arctan2(d[:,:,1],d[:,:,0])
        np.testing.assert_allclose(np.exp(1j*(heading-heading[:,:1]-angles[2:])),1,atol=4e-6)
        np.testing.assert_allclose(p[0,::12],p[:,0].tolist()+[p[0,0].tolist()],atol=1e-6)
    assert len(moved)==5600 and moved.isdisjoint(doc['scenes'][0]['nodes'])
