"""python -m scripts.matsue_horan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_horan import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    boats = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='keel':
                fixed, stages = [], []
                boats.append((fixed,stages))
                group = fixed
            if role=='fork':
                group = fixed
            if role=='shaft':
                group = []
                stages.append((m.bounds.mean(0),group))
            if role!='water':
                group.append(i)
            yield role,m
    export(path,stream,emission={'paper':[1,.39,.07]})
    def populate(doc,nodes,ids,anim,accessor):
        phase = np.linspace(0,2*np.pi,257)
        clock = accessor((phase*8/np.pi)[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        def add(parent,target,data,kind):
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))
            nodes.append(parent)
            return len(nodes)-1
        for i,(fixed,stages) in enumerate(boats):
            children = [ids[j] for j in fixed]
            moved.update(children)
            for k,(pivot,group) in enumerate(stages):
                parts = [ids[j] for j in group]
                moved.update(parts)
                for j in parts:
                    mat = nodes[j]['matrix']
                    mat[12:15] = (mat[12:15]-pivot).tolist()
                a = (-1)**(i+k)*np.radians(5)*np.sin(4*phase)
                q = np.column_stack([phase*0,phase*0,np.sin(a),np.cos(a)])
                children.append(add(dict(name=f'Dance {i}/{k}',children=parts,translation=pivot.tolist()),'rotation',q,'VEC4'))
            travel = np.column_stack([phase*0,phase*0,24*np.sin(phase)])
            roots.append(add(dict(name=f'Boat {i}',children=children),'translation',travel,'VEC3'))
        roots[:] = [j for j in roots if j not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='177782',paper='ffbd43',scarlet='cd3121',gold='ffbb2a',silk='cf251f',
                  fork='be723a',cap='da4122',drift='ffcf44',bush='268a88',shaft='683625',
                  strake='9d512f',lacquer='251e2e',deck='c48851',mat='eed39a',hashira='bd3921')
    path = OUT/'matsue_horan.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.85,-1],[0,7,10],123,None),
             ('interior',[.83,.52,-1],[0,6,0],20,None),
             ('section',[.03,.06,-1],[0,5,-11],19,None),
             ('joinery',[.68,.54,-1],[0,4.6,-12.5],5.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<6)&(abs(z)<7)&(y<12.6)&(y>1.75)&~np.isin(roles,['kawara','taruki','oar'])
        if i==2:
            return (abs(x)<10)&(z>-11.2)&(z<-8.8)&(roles!='water')
        if i==3:
            keep = (abs(x)<2)&(abs(z+12.5)<.55)&np.isin(roles,['fork','cap','bush','drift'])
            for r,shift in [('cap',[0,1.35,0]),('drift',[0,.45,-1]),('bush',[0,0,-1.2])]:
                tri[roles==r] += shift
            return keep
        return np.ones(len(x),bool)
    compare('matsue_horan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
