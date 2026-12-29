from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.uji_cha import members, row
from core.architecture.timber_monuments import builder
from scripts import uji_cha_plates as plates


def check(parts):
    vane,axle,web,boss,eye,pin,left,right,draw = parts
    for m,x,z,r in [(vane,[-2.29,1.89],0,.05),(boss,[2.14,2.26],0,.05),
                    (eye,[2.14,2.26],-.42,.035),(left,[-2.52,-2.32],0,.054),
                    (right,[1.92,2.12],0,.054),(draw,[2.29,2.47],-.42,.039)]:
        assert np.allclose(m.bounds[:,0],x)
        assert np.allclose(np.linalg.norm(m.vertices[96:,1:]-[0,z],axis=1),r)
    assert np.allclose(web.bounds,[[2.14,-.065,-.35],[2.26,.065,-.08]])
    assert np.allclose(axle.bounds,[[-2.54,-.05,-.05],[2.26,.05,.05]])
    assert np.allclose(pin.bounds,[[2.14,-.035,-.455],[2.52,.035,-.385]])


@pytest.mark.parametrize('fault',range(27))
def test_shift(fault):
    parts = [m for _,m in row()]
    check(parts)
    parts[fault//3].apply_translation(.03*np.eye(3)[fault%3])
    with pytest.raises(AssertionError):
        check(parts)


def test_stock():
    vane,axle,*_ = [m for _,m in row()]
    assert vane.volume/4.18+axle.volume/4.8 == pytest.approx(.164*.52)
    assert builder('uji_cha') is members


def test_linkage(tmp_path):
    path = tmp_path/'tea.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    nodes = doc['nodes']
    counts = Counter(n['name'].split('.')[1] for n in nodes if 'mesh' in n)
    assert counts['ridge']==7 and counts['tea']==1104
    assert counts['vane']==counts['draw']==counts['pin']==644
    anim = doc['animations'][0]
    def data(i):
        a = doc['accessors'][i]
        v = doc['bufferViews'][a['bufferView']]
        return np.frombuffer(raw,'<f4',v['byteLength']//4,end+8+v['byteOffset']).reshape(145,-1)
    def origin(i):
        return np.array(nodes[i]['matrix'][12:15])
    assert len(anim['channels'])==92*8
    for start in range(0,736,8):
        *rotors,rail = anim['channels'][start:start+8]
        def samples(channel):
            s = anim['samplers'][channel['sampler']]
            assert s['interpolation']=='STEP'
            return nodes[channel['target']['node']],data(s['output'])
        bar,travel = samples(rail)
        assert np.ptp(travel[:,1])>.4
        for ch,hole in zip(rotors,bar['children'],strict=True):
            rotor,q = samples(ch)
            pin = origin(rotor['children'][-1])
            x,_,_,w = q.T
            assert np.max(.52*abs(1-2*x*x)+.164*abs(2*x*w))<.6
            centres = rotor['translation']+np.column_stack([0*x,-pin[2]*2*x*w,pin[2]*(1-2*x*x)])
            assert np.max(abs(centres[:,1:]-(origin(hole)+[0,0,.1]+travel)[:,1:]))<2e-6
