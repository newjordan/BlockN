from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.zaan_wind import members, rotor, pierced, yoke
from core.architecture.timber_monuments import builder
from scripts import zaan_wind_plates as plates


def check(parts):
    wheel,peg,shoe,upper,lower = parts
    assert np.allclose(peg.bounds,[[1.02,-.18,-.5],[1.38,.18,.7]])
    for m,r,z in [(wheel,.18,[-.4,0]),(shoe,.183,[.08,.6])]:
        radii = np.linalg.norm(m.vertices[:,:2]-[1.2,0],axis=1)
        assert np.count_nonzero(np.isclose(radii,r))==96
        assert np.allclose(m.bounds[:,2],z)
    for m,y in [(upper,.34),(lower,-.68)]:
        assert np.allclose(m.bounds,[[-2,y,.08],[2,y+.34,.6]])


@pytest.mark.parametrize('i',range(15))
def test_damage(i):
    p = [m for _,m in list(rotor())[:2]]+[pierced(.34,0,.183,.08,.6,True).apply_translation([1.2,0,0])]
    p.extend(m for _,m in list(yoke())[:2])
    check(p)
    p[i//3].apply_translation(.06*np.eye(3)[i%3])
    with pytest.raises(AssertionError):
        check(p)


def test_precinct():
    assert builder('zaan_wind') is members
    c = Counter(r for r,m in members())
    assert c['wheel']==c['peg']==c['slipper']==c['crown']==5
    assert c['blade']==75 and c['rung']==620 and c['clap']==4960
    wheel,peg = [m for _,m in list(rotor())[:2]]
    area = 24*np.sin(np.pi/24)
    assert wheel.volume+peg.volume/3 == pytest.approx(area*1.72**2*.4)


def test_yaw_drive(tmp_path):
    path = tmp_path/'rig.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim = doc['animations'][0]
    nodes = doc['nodes']
    samples = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        assert sampler['interpolation']=='STEP'
        a = doc['accessors'][sampler['output']]
        v = doc['bufferViews'][a['bufferView']]
        samples[ch['target']['node']] = np.frombuffer(raw,'<f4',v['byteLength']//4,end+8+v['byteOffset']).reshape(193,-1)
    assert len(samples)==20
    for i in samples:
        if nodes[i]['name']!='yaw':
            continue
        assert i in doc['scenes'][0]['nodes'] and np.ptp(samples[i][:,1])>.27
        rotor_id,shoe_id,saw_id = nodes[i]['children'][-3:]
        assert len(nodes[saw_id]['children'])==23
        z,w = samples[rotor_id][:,2:].T
        x,y,_ = samples[shoe_id].T
        assert np.allclose(x+1.2,1.2*(1-2*z*z),atol=4e-7)
        assert np.allclose(y,2.4*z*w,atol=4e-7)
        assert np.max(abs(x+1.2))+.34<1.6
        assert np.array_equal(samples[saw_id][:,1],y) and np.ptp(y)==pytest.approx(2.4)
