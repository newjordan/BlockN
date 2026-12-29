"""python -m scripts.kanazawa_uchiba_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_uchiba import members, pivots, stroke
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='arbor':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Uchiba'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,(_,pivot,axis)) in enumerate(zip(groups,pivots(),strict=True)):
            angle = stroke(time,i)
            q = np.column_stack([np.outer(np.sin(angle/2),axis),np.cos(angle/2)])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            out = accessor(q,'VEC4')
            kind = 'rotation'
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stile='ad3722',bearing='167680',saddle='df9756',east='ffc630',west='ff8038',
                  gold='ffbf25',anvil='524e55',court='bab1a1',journal='9d5431',paper='fff2dc',
                  shoe='382f35',die='a8b1ba',haft='efaa51',hashira='a9361e',plate='176263')
    path = OUT/'kanazawa_uchiba.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.44,-.82],[0,11,0],97,None),
             ('interior',[1,.45,.54],[2,1.7,-4],9,None),
             ('section',[1,0,0],[0,15,0],47,(0,0)),
             ('joinery',[1,.42,-.65],[3,2.15,-6],3.3,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x<4)&(x>-9)&(z<0)&(z>-10)&~np.isin(roles,["jamb","hashira"])&(y<6)
        if i==3:
            keep = (abs(x-3)<.45)&np.isin(roles,['stile','east','west','saddle','bearing','journal'])&(abs(z+6)<1)
            tri[roles=='east'] += [0,0,-.85]
            tri[roles=='west'] += [0,0,.85]
            tri[roles=='saddle'] += [0,.5,0]
            tri[np.isin(roles,['bearing','journal'])] += [0,.72,0]
            return keep
        return y>-1
    compare('kanazawa_uchiba',tri,rgb,views,filters)


if __name__=='__main__':
    main()
