"""python -m scripts.takayama_ito_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_ito import members, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('throw','slide'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Nine clocks'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,g in enumerate(groups):
            x,z = SITES[i//2]
            phase = t*np.pi/12*(2+abs(x)//16)
            zero = t*0
            children = [ids[n] for n in g]
            moved.update(children)
            parent = dict(name=f'clock{i}',children=children)
            if not i%2:
                nodes.append(dict(children=children,translation=[0,-10,-z]))
                parent.update(children=[len(nodes)-1],translation=[0,10,z])
                target = 'rotation'
                out = accessor(np.column_stack([np.sin(phase/2),zero,zero,np.cos(phase/2)]),'VEC4')
            else:
                target = 'translation'
                out = accessor(np.column_stack([zero,np.cos(phase)-1,zero]),'VEC3')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='232337',drop='ffbe37',cap='7b2219',lath='973028',web='bf6029',stub='563629',
                  cotter='f82914',throw='f19912',roller='328f93',slide='fdcb56',robe='d12324',mask='fff2df',
                  eye='140623',journal='338e91',bearing='33304a',rail='d6341e',gold='ffbd33',hat='202039')
    path = OUT/'takayama_ito.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.56,-1],[0,14,13],156,None),
             ('interior',[.35,.16,-1],[0,13,0],15,None),
             ('section',[.01,.01,-1],[0,15,0],36,None),
             ('joinery',[.53,.43,-1],[0,10.4,0],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<7)&(z>-3)&(y<17.4)&(y>6.8)
        if i==2:
            return (abs(x)<7)&(abs(z)<1.3)&(roles!="court")
        if i==3:
            keep = (abs(x)<3)&np.isin(roles,['throw','roller','web','stub','cotter','journal','slide'])
            for r,d in [('stub',.48),('cotter',.48),('journal',.89)]:
                tri[roles==r] += np.sign(x[roles==r])[:,None,None]*[d,0,0]
            tri[roles=='cotter'] += [0,0,-1]
            tri[roles=='slide'] += [0,1,0]
            return keep
        return np.ones(len(x),bool)
    compare('takayama_ito',tri,rgb,views,filters)


if __name__=='__main__':
    main()
