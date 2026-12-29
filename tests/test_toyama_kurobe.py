import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.toyama_kurobe import members, frame, moving, RAMP, START
from core.architecture.timber_monuments import builder
from scripts import toyama_kurobe_plates as plates


def fit(parts,taper=.18):
    def corner(i,p):
        assert np.linalg.norm(parts[i].vertices-p,axis=1).min()<1e-8
    for s,i in [(-1,1),(1,4)]:
        for t in (-1,1):
            for z in (-.28,.28):
                for u in (-1,1):
                    corner(i,[8*s+.44*t,.38*u,z])
                    corner(0,[8.64*s+.2*t,.21*u,z])
            k = i+(1 if t<0 else 2)
            for z in (-.65,.65):
                for y in (-.21,.21):
                    corner(k,[8.64*s+taper*z,y,z])
                    corner(k,[8.64*s+.2*t,y,z])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(7))
def test_damage(axis,part):
    parts = [m for r,m in frame()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('pitch',[.09,.18,.24])
def test_stock(pitch):
    parts = [m for r,m in frame(pitch)]
    fit(parts,pitch)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    volume = 18.8*.76*.56+2*(5*.88**2-.88*.76*.56+.4*.42*(1.3-.56))
    assert sum(m.volume for m in parts)==pytest.approx(volume)


def test_viaduct():
    assert builder('toyama_kurobe') is members
    c = Counter(r for r,m in members())
    assert c['pier']==964 and c['inlay']==c['wedge']==964
    assert c['snow']==9920 and c['seat']==24 and c['spoke']==16


def test_haul(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'haul.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==5
    lengths = []
    for j,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        v = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,-1)
        if j==4:
            assert ch["target"]["path"]=="rotation"
            assert len(doc["nodes"][node["children"][0]]["children"])==20
            angle = 2*np.unwrap(np.arctan2(v[:,:3]@RAMP[:3,1],v[:,3]))
            assert np.allclose(angle*5,-delta,rtol=0,atol=2e-5)
            continue
        i = j//2
        if j%2==0:
            assert ch['target']['path']=='translation' and len(node['children'])>400
            delta = (-1)**i*114*(1-np.cos(np.linspace(0,2*np.pi,1153)))
            assert np.allclose(v,delta[:,None]*RAMP[:3,2])
        else:
            assert ch['target']['path']=='scale' and np.allclose(node['translation'],254*RAMP[:3,2])
            assert np.all(v[:,:2]==1)
            lengths.append(v[:,2].astype(float)*(253.8-START[i]))
            assert np.allclose(lengths[-1]+delta+START[i],253.8,rtol=0,atol=2e-5)
    assert np.allclose(sum(lengths),255.6,rtol=0,atol=2e-5)
