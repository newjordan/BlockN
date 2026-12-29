"""python -m scripts.kofu_hi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kofu_hi import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shaft':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.42,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Kai relay'
        time = np.linspace(0,16,385)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==12
        for i,group in enumerate(groups):
            a = np.pi*(i//3)/2
            x = 3.2*(i%3-1)
            pivot = np.array([x*np.cos(a)+5.4*np.sin(a),28.2,x*np.sin(a)-5.4*np.cos(a)])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            theta = .375*(1+np.cos(time*np.pi/8-i*np.pi/6))
            q = np.column_stack([np.cos(a)*np.sin(theta),time*0,np.sin(a)*np.sin(theta),np.cos(theta)])
            out = accessor(q,'VEC4')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist(),rotation=q[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jamb="bd4724",lintel="e4a251",red="df381c",tusk="00b99e",amber="ffba30",
                  ink="182641",ballast="ae8350",bush="186783")
    path = OUT/'kofu_hi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.32,-1],[0,18,0],43,None),
             ('interior',[.43,.24,-1],[0,27,2],15,(2,-1)),
             ('section',[0,0,-1],[0,18,0],41,(2,0)),
             ('joinery',[.55,.45,-1],[0,29.7,-5.4],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return y<30.6
        if i==2:
            return abs(z)<3
        if i==3:
            keep = (abs(x)<1.6)&(z<-5)&np.isin(roles,['jamb','lintel','tusk','bush','hanger','shaft'])
            tri[roles=='lintel'] += [0,1,0]
            tri[roles=='tusk'] += [0,0,-.85]
            return keep
        return y>-2
    compare('kofu_hi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
