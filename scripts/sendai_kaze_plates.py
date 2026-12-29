"""python -m scripts.sendai_kaze_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_kaze import members, BAYS, LANES, pivot
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='axle':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.35,.02]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Wind along the nave'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,x in enumerate(BAYS):
            a = .045*np.sin(t*np.pi/12)**2*np.sin(t*np.pi/2-i*np.pi/4)
            out = accessor(np.column_stack([np.sin(a),0*t,0*t,np.cos(a)]),'VEC4')
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            for j,z in enumerate(LANES):
                children = [ids[n] for n in groups[i*len(LANES)+j]]
                moved.update(children)
                p = pivot(x,z)
                for n in children:
                    mat = nodes[n]['matrix']
                    mat[12:15] = (np.array(mat[12:15])-p).tolist()
                roots.append(len(nodes))
                anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
                nodes.append(dict(children=children,translation=p))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pillar='b45522',beam='ecad64',key='079987',amber='ffb940',rose='ff4063',jade='009f88',
                  sky='239cde',iris='a64ed2',seat='346071',gold='ffce54',red='c7301e',cord='29223c')
    path = OUT/'sendai_kaze.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.26,-1],[0,14,0],120,None),
             ('interior',[-1,.07,-.32],[4,11,0],26,(0,-1)),
             ('section',[-1,.01,.01],[0,16,0],38,(0,0)),
             ('joinery',[.57,.42,-1],[2.5,22.6,11],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x>-2)&(x<22)
        if i==2:
            return abs(x)<6
        if i==3:
            keep = (abs(x-2.5)<1.2)&(z>4)&np.isin(roles,['pillar','beam','key'])
            tri[roles=='beam'] -= [1.55,0,0]
            tri[roles=='key'] += [1.65,.6,0]
            return keep
        return y>-3
    compare('sendai_kaze',tri,rgb,views,filters)


if __name__=='__main__':
    main()
