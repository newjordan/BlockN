import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nagoya_yumi import BAYS, action, follower, members, place
from core.architecture.timber_monuments import builder
from scripts import nagoya_yumi_plates as plates


def fit(parts,p):
    for s,pin in zip((-1,1),parts[2:]):
        for x,d,z in product((-2.27,-2.13),(-.06,.06),(-1.16,-.84)):
            for m in parts[:2]:
                assert np.linalg.norm(m.vertices-[x,6+s*p+d,z],axis=1).min()<1e-8
        assert np.allclose(pin.bounds,[[-2.27,5.94+s*p,-1.43],[-2.13,6.06+s*p,-.57]])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in follower()]
    fit(parts,.21)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.21)


@pytest.mark.parametrize('p',[.13,.21,.29])
def test_stock(p):
    parts = [m for r,m in follower(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.62*1.3*.64+2.19*.76*.32+2*.14*.12*.22)


def test_avenue():
    assert builder('nagoya_yumi') is members
    c = Counter(r for r,m in members())
    assert c['rim']==36 and c['seat']==1680 and c['peg']==18
    assert c['cam']==c['mask']//2==9 and c['string']==18


def test_draw(tmp_path,monkeypatch):
    def rig():
        for x in BAYS:
            yield from place(action(),x,0)
    monkeypatch.setattr(plates,'members',rig)
    path = tmp_path/'draw.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==27
    rim = next(action())[1].vertices[:,:2]-[-.75,6]
    for i,ch in enumerate(anim['channels']):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        x = BAYS[i//3]
        if i%3==0:
            assert node['translation']==[x-.75,6,0]
            assert np.allclose(np.linalg.norm(q,axis=1),1)
            a = 2*np.arctan2(q[:,2],q[:,3])
            face = (np.column_stack([np.cos(a),-np.sin(a)])@rim.T).min(1)-.75
        elif i%3==1:
            dx = q[:,0]
            assert np.allclose(face,dx-1.89,atol=1e-6,rtol=0)
            assert dx.max()==pytest.approx(.72) and not dx[:48*(i//3)].any()
        else:
            assert node['translation']==[x+2.3,0,0]
            assert np.allclose(2.3-4.3*q[:,0],dx-2,atol=1e-6,rtol=0)
