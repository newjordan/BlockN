import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.noto_kiriko import litter, float_frame, members
from core.architecture.timber_monuments import builder
from scripts import noto_kiriko_plates as plates


def fit(parts,p):
    for i,j in product(range(2),repeat=2):
        x,z = 4*i-2,4*j-2
        peg = parts[4+2*i+j]
        for mesh,ends in [(parts[j],(-.3,0)),(parts[2+i],(0,.3)),(peg,(-.4,.3))]:
            for v in product([x-p,x+p],ends,[z-p,z+p]):
                assert np.linalg.norm(mesh.vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in litter()]
    fit(parts,.075)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('p',[.05,.075,.12])
def test_stock(p):
    parts = [m for r,m in litter(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*(12+6.6)*.36-4*.6**3+4*.1*(2*p)**2)


def test_sweep():
    assert builder('noto_kiriko') is members
    for r,m in float_frame(0):
        x,y,z = m.vertices.T
        assert abs(x).max()<7
        assert (abs(z)+abs(y)*np.sin(.22)).max()<9
        assert (1.9+np.minimum(y,y*np.cos(.22))-abs(z)*np.sin(.22)).min()>0


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',lambda: ((r,m.apply_translation([x,1.9,0]))
                        for x in plates.BAYS for r,m in litter()))
    path = tmp_path/'noto.glb'
    plates.build(path)
    check(path,8)


def check(path,count):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==2*len(plates.BAYS)
    t = np.linspace(0,24,577)
    for k,ch in enumerate(anim['channels']):
        i = k//2
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==count
        assert node['translation']==[plates.BAYS[i],1.9,0]
        assert ch['target']['path']==('rotation','translation')[k%2]
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        a = .11*np.sin(t*np.pi/24)**2*np.sin(t*np.pi/3-i*np.pi/3)
        if k%2:
            assert np.allclose(q[:,0],plates.BAYS[i]+9*np.sin(t*np.pi/24)**2,atol=2e-6)
            assert np.allclose(q[:,1],1.9+1.8*a*a) and not q[:,2].any()
        else:
            assert np.allclose(q,np.column_stack([np.sin(a),0*t,0*t,np.cos(a)]))
