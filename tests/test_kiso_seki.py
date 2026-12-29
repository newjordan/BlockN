import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.kiso_seki import drum, members, raft, swing, STATIONS, place
from core.architecture.timber_monuments import builder
from scripts import kiso_seki_plates as plates


def fit(parts):
    body,boom,left,right,lever,cross = parts
    def corners(m,xs,ys,zs):
        for x in xs:
            for y in ys:
                for z in zs:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for m,xs in [(body,(-1,1)),(boom,(-1.3,10.93))]:
        corners(m,xs,(.56,1.12),(-.38,.38))
    for pin,xs in [(left,(-.52,-.44)),(right,(.44,.52))]:
        for m,w in [(body,1),(boom,.38),(pin,1.16)]:
            corners(m,xs,(.78,.9),(-w,w))
    for m,w in [(body,1),(lever,2.65)]:
        corners(m,(-w,w),(1.6,2.04),(-.22,.22))
    for m,w in [(body,1),(cross,2.65)]:
        corners(m,(-.22,.22),(2.38,2.82),(-w,w))


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in drum()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in drum()]
    assert all(m.is_volume and m.body_count==1 and m.area_faces.min()>1e-6 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        (4-4*.38*.15)*2.78+10.23*.56*.76+2*3.3*.44**2+2*.32*.08*.12)


def test_gorge():
    assert builder('kiso_seki') is members
    c = Counter(r for r,m in members())
    assert c['drum']==c['pivot']==c['ridge']==8 and c['pin']==16
    assert c['kusabi']==864 and c['kawara']==17280 and c['log']==15


def test_passage(tmp_path,monkeypatch):
    def river():
        for z in STATIONS:
            for s in (-1,1):
                yield from place(swing(),s*11,z,2 if s>0 else 0)
        yield from place(raft(),0,-72)
    monkeypatch.setattr(plates,'members',river)
    path = tmp_path/'river.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def channel(ch):
        node = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][i]['name'].split('.')[1] for i in node['children'])
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return node,roles,np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(257,-1)
    *gates,boat = map(channel,anim['channels'])
    assert len(gates)==8 and boat[1]['log']==15
    travel = boat[2][:,2]-72
    assert np.array_equal(travel[::128],[-72,72,-72])
    for node,roles,q in gates:
        x,_,z = node['translation']
        assert roles['pin']==2 and roles['boom']==1 and not roles['socket']
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,[0,2]].any()
        # Both ends of every interval intersecting the sweep envelope must be open.
        d = travel-z
        active = (np.minimum(d[:-1],d[1:])<16)&(np.maximum(d[:-1],d[1:])>-7)
        assert np.allclose(q[np.r_[active,False]|np.r_[False,active],1],np.sign(x)/np.sqrt(2))
        assert not q[::128,1].any()
