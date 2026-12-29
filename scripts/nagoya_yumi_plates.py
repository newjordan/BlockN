"""python -m scripts.nagoya_yumi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_yumi import BAYS, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='cam':
                groups.append([[],[],[]])
            if groups:
                groups[-1][0 if r in ('cam','shaft') else 2 if r=='string' else 1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.47,.08]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Nine draws'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(x,group) in enumerate(zip(BAYS,groups,strict=True)):
            a = np.maximum(0,np.minimum(1,(t-2*i)/8))*4*np.pi
            # 96 facets: exactly two vertices per frame during the draw.
            dx = .36*(1-np.cos(a))
            for g,pivot,key,data in zip(group,([x-.75,6,0],[0,0,0],[x+2.3,0,0]),
                    ('rotation','translation','scale'),
                    ([0*t,0*t,np.sin(a/2),np.cos(a/2)],[dx,0*t,0*t],[1-dx/4.3,1+0*t,1+0*t])):
                children = [ids[n] for n in g]
                moved.update(children)
                nodes.append(dict(children=children,translation=(-np.array(pivot)).tolist()))
                roots.append(len(nodes))
                out = accessor(np.column_stack(data),'VEC'+str(len(data)))
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                nodes.append(dict(children=[len(nodes)-1],translation=pivot))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shoe='de8840',tongue='ffc569',cam='ab3423',string='ffffff',arrow='ffd54e',peg='158581',mat='ecd894',seat='346071',gold='ffb930',
                  red='c7301e',mask='fff6dd',amber='ffbf34',jade='189786',indigo='214280',ink='241920',sea='287387')
    path = OUT/'nagoya_yumi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.72,-.34],[0,4,0],95,None),
             ('interior',[.23,.26,-1],[0,6,0],17,None),
             ('section',[1,.07,.02],[0,6,0],42,None),
             ('joinery',[.64,.52,-1],[-2.4,6,-1],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<5.9)&(z> -3.1)&(z<3.55)&(y>0)&(y<11.6)
        if i==2:
            return (x<.2)&(x>-5.9)
        if i==3:
            keep = (abs(x)<5)&np.isin(roles,['shoe','peg','tongue','cam'])
            tri[roles=='peg'] += [0,0,-1.1]
            tri[roles=='tongue'] += [-1,0,0]
            return keep
        return y>-3.1
    compare('nagoya_yumi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
