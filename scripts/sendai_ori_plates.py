"""python -m scripts.sendai_ori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_ori import members, DROPS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='spine':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Travelling folds'
        time = np.linspace(0,12,289)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==len(DROPS)*6
        for i,group in enumerate(groups):
            x,z = DROPS[i//6]
            j = i%6
            pivot = np.array([x,14-1.6*j,z])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            theta = .055*np.sin(time*np.pi/3-z*np.pi/48+x*.1-j*np.pi/3)
            q = np.column_stack([np.sin(theta),time*0,time*0,np.cos(theta)])
            out = accessor(q,'VEC4')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            if j:
                nodes[-1]['children'].append(len(nodes))
            else:
                roots.append(len(nodes))
            nodes.append(dict(children=children,translation=[0,-1.6,0] if j else pivot.tolist(),rotation=q[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(west='df9942',east='b85621',drift='009680',red='bc3315',gold='ffc646',silk='fff5cf',
                  lime='43bc79',rose='f52e68',iris='8f44eb',azure='009cde',saffron='ff790a')
    path = OUT/'sendai_ori.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.61,-1],[0,11,0],103,None),
             ('interior',[.29,.13,-1],[0,12,10],45,(2,-2)),
             ('section',[0,0,-1],[0,13,0],43,(2,-2)),
             ('joinery',[.46,.72,-1],[0,17,0],12,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return z<24
        if i==2:
            return abs(z)<2.6
        if i==3:
            tri[roles=='east'] += [0,1.5,1.7]
            tri[roles=='drift'] += [0,2,-1]
            return (abs(z)<1)&np.isin(roles,['east','west','drift'])
        return y>-2
    compare('sendai_ori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
