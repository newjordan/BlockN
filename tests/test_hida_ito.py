from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.hida_ito import journal, members, machinery
from core.architecture.timber_monuments import builder
from scripts import hida_ito_plates as plates


def fit(parts):
    def seats(m,points):
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    for sign,m in zip((-1,1),parts):
        seats(m,[[.55,.6*sign,0],[0,.43*sign,0],[0,.1*sign,.43],[0,.305*sign,.305]])
    for s,key in zip((-1,1),parts[2:]):
        point = [.2,.98+s*.018,s*.92]
        seats(key,[point,[.92,.84,s*.92],[0,.8,s*.92],[0,.9,s*1.04]])
        seats(parts[0],[point,[.32,.55,s*.92]])
        seats(parts[1],[[.32,.55,s*.92],[.4,.8,s*.92]])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in journal()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in journal()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    bore = .86**2-2*.25**2
    assert sum(m.volume for m in parts)==pytest.approx(
        1.1*(2.6*1.6-bore)+2*(.64*.36*.4+1.2*.24*.18))
    assert .42<min(.43,.61/np.sqrt(2))


def test_house():
    assert builder('hida_ito') is members
    c = Counter(r for r,m in members())
    assert c['saddle']==c['lid']==c['drum']==c['line']==8 and c['wedge']==16
    assert c['face']==9 and c['seat']==420 and c['kawara']>18000


def test_payout(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',machinery)
    path = tmp_path/'ito.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    drop = 2.1*(1-np.cos(np.linspace(0,2*np.pi,129)))
    assert len(anim['channels'])==4
    for ch in anim['channels']:
        parent = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][j]['name'].split('.')[1] for j in parent['children'])
        output = anim['samplers'][ch['sampler']]['output']
        view = doc['bufferViews'][doc['accessors'][output]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(129,-1)
        if ch['target']['path']=='rotation':
            _,y,z = parent['translation']
            assert y==14 and abs(z)==3 and roles['drum']==4 and roles['wheel']==2
            assert not q[:,1:3].any()
            assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
            payout = -np.sign(z)*1.4*np.arctan2(q[:,0],q[:,3])
        elif ch['target']['path']=='scale':
            assert roles=={'line':8} and parent['translation']==[0,14,0]
            assert (q[:,::2]==1).all()
            payout = 3*(q[:,1]-1)
        else:
            assert roles['face']==9 and roles['beam']==2 and not q[:,::2].any()
            payout = -q[:,1]
            assert np.min(7-payout)>1.6
        assert payout==pytest.approx(drop,abs=1e-6)
