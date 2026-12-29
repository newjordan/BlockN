import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.matsue_kagami import wheel, members, motion, tooth, PINS, P, H, D, SITES
from core.architecture.timber_monuments import builder
from scripts import matsue_kagami_plates as plates


def fit(parts):
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for j,s in enumerate((-1,1)):
        for x,y in product((-.14,.14),repeat=2):
            seat(parts[j],(x,y,s*.42))
            seat(parts[2],(x,y,s*1.18))
            seat(parts[27+j],(x,y,s*1.07))
        for i,(x,y) in enumerate(PINS):
            seat(parts[3+i*3],(x+.09,y,s*.24))
            for u,v in product((-.05,.05),repeat=2):
                seat(parts[j],(x+u,y+v,s*.24))
                seat(parts[4+i*3+j],(x+u,y+v,s*.24))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(29))
def test_damage(axis,part):
    parts = [m for r,m in wheel()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    m = list(wheel())[1][1]
    assert m.is_volume and m.euler_number==-16
    assert not ((m.triangles[:,:,2].min(1)>.41)&(m.face_normals[:,2]<0)).any()
    v = m.vertices
    rim = v[(np.linalg.norm(v[:,:2],axis=1)>1.19999)&(v[:,2]>.41),:2]
    rim = rim[np.argsort(np.arctan2(rim[:,1],rim[:,0]))]
    area = np.linalg.det(np.stack([rim,np.roll(rim,-1,axis=0)],axis=1)).sum()/2
    assert m.volume==pytest.approx(.18*(area-.28**2-8*.1**2))


def test_theatre():
    assert builder('matsue_kagami') is members
    c = Counter(r for r,m in members())
    assert c['rack']==140 and c['roller']==80 and c['dog']==160
    assert c['moon']==230 and c['seat']==1170 and c['pile']==465


def test_drive(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'drive.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==15
    tracks = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        assert acc['count']==577
        tracks[node['name']] = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
        _,i,s = node['name'].split('_')
        if int(s):
            assert node['translation']==[SITES[int(i)]+int(s)*D,H,0]
            assert len(doc['nodes'][node['children'][0]]['children'])==29
    # Distance from nearest roller centre to actual machined tooth segments.
    v = tooth().vertices[1:66,:2]
    edges = np.diff(v,axis=0)
    for i in range(5):
        lift = tracks[f'moon_{i}_0'][:,1]
        assert lift.argmax()==192+48*i and np.isclose(lift.max(),6*P)
        for s in (-1,1):
            q = tracks[f'moon_{i}_{s}']
            angle = -2*s*np.arctan2(q[:,2],q[:,3])
            assert np.allclose(angle,lift) and np.allclose(np.linalg.norm(q,axis=1),1)
            a = angle-np.rint(angle/P)*P
            center = np.column_stack([-np.cos(a),np.sin(a)-a])
            d = center[:,None,:]-v[:-1]
            t = ((d*edges).sum(2)/(edges**2).sum(1)).clip(0,1)
            gap = np.linalg.norm(d-t[:,:,None]*edges,axis=2).min(1)-.09
            assert gap.min()>0 and gap.max()<.009
