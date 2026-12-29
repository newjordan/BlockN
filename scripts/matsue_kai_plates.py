"""python -m scripts.matsue_kai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_kai import members, HEIGHT, festival
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    boats = []

    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='keel':
                fixed, stages, banks = [], [], []
                boats.append((fixed,stages,banks))
                group = fixed
            if boats:
                if role in ('fork','shoe'):
                    group = fixed
                if role=='shaft':
                    group = []
                    stages.append((m.bounds.mean(0),group))
                if role=='race':
                    pivot = m.bounds.mean(0)
                    pivot[1] = HEIGHT
                    group, blade = [], []
                    banks.append((pivot,group,blade))
                if role=='eye':
                    group = blade
                group.append(i)
            yield role,m
    export(path,stream,emission={'paper':[1,.39,.07]})

    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,2*np.pi,481)
        clock = accessor((t*8/np.pi)[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()

        def track(a,axis):
            q = np.zeros((len(t),4))
            q[:,axis] = np.sin(a/2)
            q[:,3] = np.cos(a/2)
            return accessor(q,'VEC4')

        def local(group,pivot):
            parts = [ids[j] for j in group]
            moved.update(parts)
            for j in parts:
                mat = nodes[j]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            return parts

        def add(name,parts,pivot,data,target='rotation'):
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=data,interpolation='LINEAR'))
            nodes.append(dict(name=name,children=parts,translation=pivot.tolist()))
            return len(nodes)-1

        dance = {s:track(s*np.radians(10)*np.sin(4*t),2) for s in (-1,1)}
        travel = accessor(np.column_stack([t*0,t*0,12*np.sin(t)]),'VEC3')
        zero = np.zeros(3)
        for i,(fixed,stages,banks) in enumerate(boats):
            children = local(fixed,zero)
            for k,(pivot,group) in enumerate(stages):
                children.append(add(f'Dance {i}/{k}',local(group,pivot),pivot,dance[(-1)**(i+k)]))
            phase = 8*t+.4*abs(i-2)
            for s in (-1,1):
                yaw = track(s*np.radians(23)*np.sin(phase)*np.cos(t),1)
                dip = track(-s*np.radians(10)*np.cos(phase),2)
                for k,(pivot,fork,blade) in enumerate(banks):
                    if s*(pivot[0]-festival.FLEET[i][0])>0:
                        j = add(f'Dip {i}/{k}',local(blade,pivot),zero,dip)
                        children.append(add(f'Sweep {i}/{k}',local(fork,pivot)+[j],pivot,yaw))
            roots.append(add(f'Boat {i}',children,zero,travel,'translation'))
        roots[:] = [j for j in roots if j not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='177782',bank='76864d',paper='ffbd43',scarlet='cd3121',gold='ffbb2a',silk='cf251f',
                  shoe='a56031',thole='edaf60',drift='ffcf44',race='268a88',axle='ffbc24',ear='ce4822',
                  eye='383658',kingpin='372637',blade='f34021',loom='f7bc60',
                  strake='9d512f',lacquer='251e2e',deck='c48851',mat='eed39a',hashira='bd3921')
    path = OUT/'matsue_kai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.76,-1],[0,9,40],154,None),
             ('interior',[.83,.52,-1],[0,5,0],22,None),
             ('section',[.03,.06,-1],[0,8,0],22,None),
             ('joinery',[.72,.54,-1],[4,3.12,0],2.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(abs(z)<7.7)&(tri[:,:,1].max(1)<8.01)&(tri[:,:,1].min(1)>1.75)&~np.isin(roles,['kawara','taruki'])
        if i==2:
            return (abs(x)<10)&(abs(z)<.56)&(roles!='water')
        if i==3:
            keep = (abs(x-4)<.85)&(abs(z)<.53)&np.isin(roles,"shoe thole drift kingpin button race neck ear eye grip axle".split())
            for r,h in [('thole',.23),('kingpin',.23),('button',.23),('race',.48),('neck',.48),('ear',.48),('eye',.82),('grip',.82)]:
                tri[roles==r] += [0,h,0]
            tri[roles=='drift'] += [.36,0,0]
            tri[roles=='axle'] += [0,.48,-.44]
            return keep
        return np.ones(len(x),bool)
    compare('matsue_kai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
