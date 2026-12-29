"""python -m scripts.echizen_nagashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echizen_nagashi import members, pose, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='grip':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Nagashi'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,(x,z)) in enumerate(zip(groups,SITES,strict=True)):
            p = np.array([x,2.18,z])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            def channel(kind,data):
                out = accessor(data,'VEC3' if kind=='translation' else 'VEC4')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            position,a = pose(time,i)
            channel('translation',position)
            channel('rotation',np.column_stack([np.sin(a/2),np.zeros((len(time),2)),np.cos(a/2)]))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(soseki='868483', lotus='bab8af', hashira='ae4027', masu='db9951',
                  hijiki='ae4027', makito='edc584', kanawa='ba522c', ari='be542c',
                  rail='ce4020', baluster='db6632', lattice='954226', komisen='ffcc53')
    COLORS.update(end='d58641',side='944227',toe='ffbf29',heel='148179',pulp='70afa8',deck='cba677',
                  sole='653726',grip='c33321',reed='f4ddac',edge='ca7334',rim='e99839',thread='795439',
                  paper='fff8da',indigo='193367',sun='d6371e',mast='783a20',spar='db9638',foot='676466')
    path = OUT/'echizen_nagashi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.48,-1],[0,8,-12],76,None),
             ('interior',[-.52,.39,-1],[0,11,0],44,(2,-4.5)),
             ('section',[.48,.53,-1],[7,1.3,-33],6,(2,-33)),
             ('joinery',[.75,.67,-1],[9,1,-33.9],4.3,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<19)&(abs(z)<12)&(y<16.1)&(roles!='kawara')
        if i==2:
            return (abs(x-7)<3)&(abs(z+33)<2)&(y>0)
        if i==3:
            keep = (x>7)&(x<10)&(z<-33)&np.isin(roles,['side','end','heel','toe'])
            for role,d in [('end',[0,0,1.16]),('heel',[.27,.59,0]),('toe',[.52,-.5,0])]:
                tri[keep&(roles==role)] += d
            return keep
        return y>-1
    compare('echizen_nagashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
