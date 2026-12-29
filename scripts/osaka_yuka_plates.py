"""python -m scripts.osaka_yuka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_yuka import members, CENTER, ANGLES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    rollers, table = [], []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='roller':
                rollers.append(i)
            if role in ('track','turntable','deck','screen','rib','mat','leg','lectern'):
                table.append(i)
            yield role,m
    export(path,stream,emission={'lamp':[1,.33,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Narrator exchange'
        t = np.linspace(0,12,129)
        clock = accessor(t[:,None],'SCALAR')
        angle = np.pi*(1-np.cos(t*np.pi/6))/2
        roots = doc['scenes'][0]['nodes']
        moving = set()
        def rotate(group,pivot,axis,half):
            children = [ids[j] for j in group]
            moving.update(children)
            for j in children:
                mat = nodes[j]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            q = np.column_stack([np.sin(half[:,None])*axis,np.cos(half)])
            out = accessor(q,'VEC4')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        rotate(table,CENTER,[0,1,0],angle/2)
        for a,j in zip(ANGLES,rollers,strict=True):
            axis = np.array([np.cos(a),0,-np.sin(a)])
            rotate([j],CENTER+3.2*axis+[0,1.2,0],axis,-4*angle)
        roots[:] = [j for j in roots if j not in moving]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbf26',red='dc251d',indigo='24478e',lamp='ff7834',stage='db9956',
                  pillar='b12914',seat='a22222',screen='efae38',mat='bd2622',deck='eba661',
                  cheek='c75325',sleeper='98613b',key='ffc125',pin='234751',roller='299188',
                  boss='ffcb45',coffer='28405c',masking='592524',lectern='241918')
    path = OUT/'osaka_yuka.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.54,-1],[0,10,-5],82,None),
             ('interior',[.23,.12,-1],[1,8,3],44,None),
             ('section',[0,0,-1],[0,12,0],56,None),
             ('joinery',[.63,.56,-1],[16.2,1.1,0],3.35,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z>-8)&(y<16)
        if i==2:
            return (z>0)&(z<16)
        if i==3:
            keep = (abs(x-16.2)<.75)&(abs(z)<.48)&np.isin(r,['sleeper','cheek','roller','key','pin'])
            tri[r=='roller',:,1] += .88
            tri[r=='pin',:,0] += .76
            tri[r=='key',:,2] -= .68
            return keep
        return np.ones(len(x),bool)
    compare('osaka_yuka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
