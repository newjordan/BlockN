"""python -m scripts.kaga_ito_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kaga_ito import members, BAYS, Z
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    starts = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='boat':
                starts.append(i)
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Two picks per cycle'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        def parent(start,count,p):
            children = [ids[i] for i in range(start,start+count)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        def drive(key,values):
            out = accessor(values,'VEC4' if key=='rotation' else 'VEC3')
            nodes[-1][key] = values[0].tolist()
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes)-1,path=key)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        for j,(start,x) in enumerate(zip(starts,BAYS,strict=True)):
            phase = (time+1)*np.pi/2
            # Park beyond the selvedge before changing shed.
            travel = np.clip(2*np.cos(phase),-1,1)
            lift = np.clip(2*np.sin(phase),-1,1)*(-1)**j
            zero = np.zeros_like(time)
            parent(start,2,np.zeros(3))
            drive('translation',np.column_stack((3.7*(1-travel),zero,zero)))
            for k in range(4):
                side = 2*(k%2)-1
                parent(start+2+16*k,16,np.array([x,3.5,Z+5*side]))
                angle = np.arctan(side*lift*(-1)**(k//2)/5)
                drive('rotation',np.column_stack((np.sin(angle/2),zero,zero,np.cos(angle/2))))
                drive('scale',np.column_stack((zero+1,zero+1,1/np.cos(angle))))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='40504b',court='bda887',rose='f1453b',indigo='278bb8',gold='ffbf48',
                  leg='a62d1c',comb='e89d53',blade='14978d',stile='ad4527',boat='ffd342',
                  bobbin='f7f0c0',roller='9e351f',reel='e99338',rail='b43319')
    path = OUT/'kaga_ito.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.4,.43,-1],[20,10,1],124,None),
             ('interior',[.55,.52,-1],[14,4,Z],24,(2,Z-4.8)),
             ('section',[-1,.29,-.24],[14,4,Z],15,(0,14)),
             ('joinery',[.54,.48,-1],[18.05,7.25,Z-5],4.2,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-14)<17)&(abs(z-Z)<10)&(y<10)
        if i==2:
            return (abs(x-14)<5.5)&(abs(z-Z)<6)&(y<9)&(y>0)
        if i==3:
            keep = (abs(x-18.6)<2)&(abs(z-Z+5)<1)&np.isin(roles,['stile','comb','blade'])
            tri[keep&(roles=='comb'),:,0] -= .84
            tri[keep&(roles=='blade'),:,1] += .94
            return keep
        return y>-3
    compare('kaga_ito',tri,rgb,views,filters)


if __name__=='__main__':
    main()
