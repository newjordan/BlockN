"""python -m scripts.hirosaki_renge_plates [--reload]"""
import sys
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from .castle_plates import view
import numpy as np
from core.architecture.hirosaki_renge import axes, members, segment, PITCH
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(rose='fa457a',cream='fff1ab',rib='aa174b',gold='ffb22b',snow='edf7ff',field='c5daee',
                  lacquer='b3281b',ink='192141',fire='ff9224',fork='96401d',tongue='edac58',peg='158887',
                  capnut='ffba28',seat='692821',cedar='b46a3f')
    export(path,members,emission={'fire':[1,.24,.02],'rose':[.3,.03,.06],'cream':[.32,.23,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Snow lotus / double flexion'
        t = np.linspace(0,10,601)
        clock = accessor(t[:,None],'SCALAR')
        counts = [len(list(segment(b))) for b in (False,True)]
        start = len(ids)-len(list(axes()))*sum(counts)
        roots = doc['scenes'][0]['nodes']
        moving = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moving]
        for j,(p,f) in enumerate(axes()):
            roots.append(len(nodes))
            wave = np.sin(np.pi*t/10)**(2+j//8%4+j%2)
            for tip,count in enumerate(counts):
                delta = np.array([0,tip*PITCH,0])
                children = [ids[i] for i in range(start,start+count)]
                start += count
                for i in children:
                    mat = nodes[i]['matrix']
                    mat[12:15] = (mat[12:15]-p-delta).tolist()
                if not tip:
                    children.append(len(nodes)+1)
                angle = np.deg2rad(-50*wave**2 if tip else 74*wave)/2
                q = np.column_stack((np.sin(angle[:,None])*f[:,0],np.cos(angle)))
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
                anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
                nodes.append(dict(children=children,translation=(delta if tip else p).tolist(),rotation=q[0].tolist()))
    rig(path,populate)


def bloom(path):
    # Read the actual mid-cycle quaternion keys into a temporary posed GLB.
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    for channel in anim['channels']:
        sampler = anim['samplers'][channel['sampler']]
        acc = doc['accessors'][sampler['output']]
        offset = doc['bufferViews'][acc['bufferView']]['byteOffset']
        q = struct.unpack_from('<4f',raw,end+8+offset+300*16)
        doc['nodes'][channel['target']['node']]['rotation'] = q
    text = json.dumps(doc,separators=(',',':')).encode()
    text += b' '*(-len(text)%4)
    with TemporaryDirectory() as tmp:
        posed = Path(tmp)/path.name
        posed.write_bytes(struct.pack('<4sIII4s',b'glTF',2,len(raw)-end+20+len(text),len(text),b'JSON')+text+raw[end:])
        tri,rgb,_ = reload(posed)
    x,_,z = tri.mean(1).T
    mask = (abs(x-20)<8.5)&(abs(z+24)<8.5)
    view(tri[mask],rgb[mask],[.38,1,-.54],[20,6,-24],17,(1200,1200),None).save(OUT/'hirosaki_renge-bloom.png')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'hirosaki_renge.glb'
    if '--reload' not in sys.argv:
        build(path)
    bloom(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.54,-1],[20,8,-7],136,None),
             ('interior',[.47,.41,-1],[20,6,-24],13,(2,-24.8)),
             ('section',[-1,.01,0],[20,5.4,-24],13,(0,20)),
             ('joinery',[.52,.45,-1],[20,7.8,-26.25],3.25,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        center = (abs(x-20)<4)&(abs(z+24)<4)&(roles!='field')
        if i in (1,2):
            return center
        if i==3:
            keep = (abs(x-20)<.8)&(z<-26)&(abs(y-7.8)<.65)&np.isin(roles,['shoe','peg','capnut','tongue','fork'])
            for role,d in [('tongue',.42),('fork',-.42),('shoe',.58)]:
                mask = keep&(roles==role)
                tri[mask,:,1] += d if role!='shoe' else d*np.sign(y[mask,None]-7.8)
            mask = keep&(roles=='capnut')
            tri[mask,:,0] += .32*np.sign(x[mask,None]-20)
            return keep
        return np.ones(len(x),bool)
    compare('hirosaki_renge',tri,rgb,views,filters)


if __name__=='__main__':
    main()
