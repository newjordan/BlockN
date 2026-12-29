"""python -m scripts.aki_mai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aki_mai import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        pivot = None
        for i,(r,m) in enumerate(members()):
            if r=='water':
                groups.append((i,i+1,None,'water'))
            if r=='pivot' and pivot is None:
                pivot = m.bounds.mean(0)
                first = i
            if r=='fork' and pivot is not None:
                groups.append((first,i,pivot,'bridge'))
                pivot = None
                first = i
            if r=='ridge' and groups and groups[-1][-1]=='bridge':
                groups.append((first,i+1,None,'raft'))
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,16,129)
        lift = 1.2*np.sin(t*np.pi/16)**2
        angle = np.arcsin(lift/12)
        zero = t*0
        clock = accessor(t[:,None],'SCALAR')
        anim['name'] = 'Aki tide'
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,p,kind in groups:
            children = [ids[j] for j in range(start,end)]
            moved.update(children)
            parent = dict(children=children,name=kind)
            if p is not None:
                for j in children:
                    mat = nodes[j]['matrix']
                    mat[12:15] = (mat[12:15]-p).tolist()
                parent['translation'] = p.tolist()
                target = 'rotation'
                out = accessor(np.column_stack([np.sin(angle/2),zero,zero,np.cos(angle/2)]),'VEC4')
            else:
                target = 'translation'
                surge = zero if kind=='water' else 12*(1-np.cos(angle))
                out = accessor(np.column_stack([zero,lift,surge]),'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(parent)
        roots[:] = [j for j in roots if j not in moved]
    rig(path,populate)
    print(len(groups),'tidal groups')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='39808d',pillar='da3520',brocade='a32220',silk='f8ac37',rail='ce3420',
                  fork='954426',lid='dc8446',cotter='ffd353',liner='633225',pivot='e1ac60',
                  boards='e6b780',kawara='35485a',plank='efbf87',coffer='c97430',masu='f1ae49')
    path = OUT/'aki_mai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.81,-1],[0,3,-24],129,None),
             ('interior',[.52,.61,1],[0,3,-31],31,None),
             ('section',[1,.03,-.03],[0,5,-16],57,None),
             ('joinery',[1,.72,-.48],[2.6,.25,-10.84],3.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z<-21)&(z>-44)&(y<7.49)&~np.isin(roles,['kawara','fascia','taruki'])
        if i==2:
            return (x<.2)&(x>-5)&(z>-45)&(roles!='water')
        if i==3:
            keep = (x>2)&(abs(z+10.84)<1)&np.isin(roles,['fork','lid','cotter','liner'])
            tri[roles=='lid'] += [0,.67,0]
            tri[roles=='fork'] -= [0,.52,0]
            tri[roles=='cotter'] += [.76,.06,0]
            return keep
        return np.ones(len(x),bool)
    compare('aki_mai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
