"""python -m scripts.kiso_hasami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_hasami import members, CELLS, START, BANK
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='fore':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Scissors across the Kiso'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        angle = np.deg2rad(START+19*(1-np.cos(t*np.pi/12)))
        for i,g in enumerate(groups):
            cell = CELLS[i//2]
            x = 8*cell*np.cos(angle)
            phase = (2*(i%2)-1)*(angle-angle[0])
            zero = t*0
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-x[0],0,-BANK]))
            roots.append(len(nodes))
            for target,data in [('rotation',[zero,np.sin(phase/2),zero,np.cos(phase/2)]),
                                ('translation',[x,zero,zero+BANK])]:
                out = accessor(np.column_stack(data),'VEC'+str(len(data)))
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(name=f'shear{i}',children=[len(nodes)-1],translation=[x[0],0,BANK]))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='176579',rail='d5331b',lamp='ffb034',gold='ffbb21',mat='dbb961',desk='982312',
                  paper='ffedc1',fore='c65c21',aft='ef983d',eye='edac42',
                  pivot='286074',cap='ffc123',boom='ce3b14',log='bd8052',hashira='a92816')
    COLORS['return'] = 'ff9231'
    path = OUT/'kiso_hasami.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.73,-1],[0,17,1],113,None),
             ('interior',[.38,.75,-1],[0,17,6],21,None),
             ('section',[1,.02,-.02],[0,28,4],66,None),
             ('joinery',[.48,.82,-1],[0,.86,-9],4.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<9)&(z>1)&(y<20.8)&(y>15.5)
        if i==2:
            return (x<.35)&(x>-9)&(roles!='sea')
        if i==3:
            keep = (abs(x)<1)&(z<-7)&np.isin(roles,['pivot','cap','fore','aft'])
            tri[roles=='fore'] -= [.32,0,1.12]
            tri[roles=='aft'] += [.32,0,1.12]
            tri[(roles=='cap')&(y>1)] += [0,.83,0]
            tri[(roles=='cap')&(y<1)] -= [0,.83,0]
            return keep
        return np.ones(len(x),bool)
    compare('kiso_hasami',tri,rgb,views,filters)


if __name__=='__main__':
    main()
