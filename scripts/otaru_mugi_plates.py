"""python -m scripts.otaru_mugi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otaru_mugi import members, pose, QUAYS, LOOP
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='back':
                groups.append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.42,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Endless barley chain'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,start in enumerate(groups):
            x = QUAYS[i//24]
            u,y,a = np.array([pose(LOOP*(i%24+s)/24) for s in t]).T
            pos = np.stack([x+u,y,0*t],1)
            q = np.stack([0*t,0*t,np.sin(a/2),np.cos(a/2)],1)
            children = [ids[k] for k in range(start,start+5)]
            moved.update(children)
            # Strip the assembled rest pose before applying absolute path keys.
            nodes.append(dict(children=children,translation=(-pos[0]).tolist()))
            nodes.append(dict(children=[len(nodes)-1],rotation=[0,0,-q[0,2],q[0,3]]))
            roots.append(len(nodes))
            for key,data,kind in [('translation',pos,'VEC3'),('rotation',q,'VEC4')]:
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
                anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))
            nodes.append(dict(name=f'scoop{i}',children=[len(nodes)-1],translation=pos[0].tolist(),rotation=q[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='a02e20',gold='ffa739',pin='10777a',lintel='d68136',post='863722',amber='ffac32',
                  canal='32657b',brass='ffbf49',lip='e2431c',crate='d99449',band='432c29',drum='284657')
    path = OUT/'otaru_mugi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.63,.56,-1],[0,9,10],136,None),
             ('interior',[.42,.8,-1],[0,2,13],24,None),
             ('section',[0,.02,-1],[0,13,0],30,None),
             ('joinery',[.8,.62,-1],[3,19.6,-2],5.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z>=6)&(z<18)&(y<8)&(roles!='ishi')
        if i==2:
            return (abs(x)<10)&(z>-1)&(z<5)&(y>=0)
        if i==3:
            keep = (abs(x)<4.5)&(z<-1)&(y>17)&np.isin(roles,['post','lintel','pin'])
            tri[roles=='pin'] += [0,0,-1.22]
            tri[roles=='lintel'] += [0,1.69,0]
            return keep
        return y>=-3
    compare('otaru_mugi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
