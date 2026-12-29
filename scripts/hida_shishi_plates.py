"""python -m scripts.hida_shishi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_shishi import BAYS, members, LENGTH, RADIUS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='jaw':
                groups.append([[],[],[]])
                index = 0
            elif r=="slider":
                index = 1
            elif r=="socket":
                index = 2
            if groups:
                groups[-1][index].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.47,.08]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Mountain roar'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(z,group) in enumerate(zip(BAYS,groups,strict=True)):
            a = -.25*(1-np.cos(np.clip((t-2*i)/12,0,1)*6*np.pi))
            run = RADIUS*np.cos(a)
            rise = np.sqrt(LENGTH**2-run**2)
            low = 6+RADIUS*np.sin(a)-rise
            b = np.arccos(run/LENGTH)-np.arccos(RADIUS/LENGTH)
            for j,g in enumerate(group):
                pivot = [0,6 if j==0 else float(low[0]),z]
                children = [ids[n] for n in g]
                moved.update(children)
                nodes.append(dict(children=children,translation=(-np.array(pivot)).tolist()))
                roots.append(len(nodes))
                def channel(key,data):
                    out = accessor(np.column_stack(data),'VEC'+str(len(data)))
                    anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
                    anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                if j!=1:
                    angle = a if j==0 else b
                    channel('rotation',[0*t,0*t,np.sin(angle/2),np.cos(angle/2)])
                if j:
                    channel('translation',[0*t,low,z+0*t])
                nodes.append(dict(children=[len(nodes)-1],translation=pivot))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket='c87935',link='ffba68',tusk='008988',eye='552825',amber='ffbc38',
                  mask='b71d16',mane='f7dc95',ear='962821',lip='e83919',jaw='942118',ivory='fff7cc',
                  mat='ecd894',seat='346071',gold='ffb930',red='c7301e',ink='241920')
    path = OUT/'hida_shishi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.56,-.64],[-5,7,0],93,None),
             ('interior',[.82,.23,-1],[0,7,0],15,None),
             ('section',[.04,.08,-1],[-7,9,0],29,None),
             ('joinery',[.36,.28,-1],[1.2,5,-2.24],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(z)<4.9)&(abs(x)<5)&(y<11)
        if i==2:
            return (z>-.1)&(z<5.92)
        if i==3:
            keep = (abs(z+2.24)<.38)&np.isin(roles,['socket','tusk','link','eye'])
            tri[roles=='tusk'] += [.54,-.64,-.94]
            tri[roles=='link'] += [-.65,.77,.86]
            return keep
        return y>-3.1
    compare('hida_shishi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
