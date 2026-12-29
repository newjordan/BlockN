"""python -m scripts.hida_seri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_seri import members, trains, REST
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={'amber':[.95,.35,.08]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Karakuri lift'
        time = np.linspace(0,10,241)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        first = min(i for i,n in ids.items() if '.arm.' in nodes[n]['name'])
        moved = set()
        def drive(kind,values):
            out = accessor(values,'VEC4' if kind=='rotation' else 'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        angle = REST+.58*np.sin(np.pi*time/10)**2
        for stock,origin,a in trains(angle):
            xyz = np.column_stack(np.broadcast_arrays(*origin))
            children = []
            for _,m in stock:
                n = ids[first]
                first += 1
                children.append(n)
                mat = nodes[n]["matrix"]
                mat[12:15] = m.vertices[0].tolist()
                # Export baked the rest rotation into the mesh. Undo it once.
                if np.ndim(a):
                    c,s = np.cos(a[0]),np.sin(a[0])
                    mat[:6] = [c,-s,0,0,s,c]
            moved.update(children)
            drive('translation',xyz)
            group = dict(children=children,translation=xyz[0].tolist())
            if np.ndim(a):
                q = np.column_stack([time*0,time*0,np.sin(a/2),np.cos(a/2)])
                drive('rotation',q)
                group['rotation'] = q[0].tolist()
            roots.append(len(nodes))
            nodes.append(group)
        assert first==len(ids)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(arm='e19c49',bush='17888a',peg='ffc024',runner='6a222a',red='be3817',gold='efa52a',
                  robe='af212b',mask='fff2d8',amber='ffc544',stage='cb5431',lacquer='76212b',wheel='372130')
    path = OUT/'hida_seri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.38,-1],[0,14,0],74,None),
             ('interior',[.37,.14,-1],[0,6,0],14,(2,-4)),
             ('section',[0,0,-1],[0,14,0],44,(2,0)),
             ('joinery',[.4,.45,-1],[0,4.25,-1.5],7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<6)&(y<15)
        if i==2:
            return abs(x)<18
        if i==3:
            keep = (abs(x)<2.4)&(y<6.3)&(((roles=='peg'))|((z<-.8)&np.isin(roles,['arm','bush'])))
            tri[roles=='peg'] += [0,0,-.42]
            tri[roles=='bush'] += [0,0,-.22]
            return keep
        return y>-2
    compare('hida_seri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
