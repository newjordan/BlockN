"""python -m scripts.ojiya_sarashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ojiya_sarashi import members, winding, LANES, H, D, LARGE, SMALL
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('arbor','web'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Sarashi'
        time = np.linspace(0,12,577)
        clock = accessor(time[:,None],'SCALAR')
        a,b,left,right,y,z,t,length = winding(time)
        zero = np.zeros_like(time)
        def quat(angle):
            return np.column_stack([np.sin(angle/2),zero,zero,np.cos(angle/2)])
        def sample(data,kind):
            anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))
            return len(anim['samplers'])-1
        turns = [sample(quat(q),'VEC4') for q in (left,right,-t)]
        weights = [sample(((r-r[0])/(r[len(time)//2]-r[0]))[:,None],'SCALAR') for r in (a,b)]
        stretch = sample(np.column_stack([zero+1,zero+1,length/length[0]]),'VEC3')
        def bind(node,kind,sampler):
            anim['channels'].append(dict(sampler=sampler,target=dict(node=node,path=kind)))
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==3*len(LANES)
        for i,group in enumerate(groups):
            x,k = LANES[i//3],i%3
            children = [ids[n] for n in group]
            moved.update(children)
            parent = len(nodes)
            roots.append(parent)
            bind(parent,'rotation',turns[k])
            if k==2:
                p = np.array([x,y[0],z[0]])
                c,s = np.cos(t[0]),np.sin(t[0])
                rest = np.array([[1,0,0],[0,c,s],[0,-s,c]])
                bind(parent,'translation',sample(np.column_stack([zero+x,y,z]),'VEC3'))
                bind(parent,'scale',stretch)
                rotation = quat(-t)[0].tolist()
            else:
                p = np.array([x,H,(-D,D)[k]])
                rest = np.eye(3)
                rotation = [0,0,0,1]
                bolt = children[-1]
                mesh = doc['meshes'][nodes[bolt]['mesh']]
                prim, = mesh['primitives']
                if 'targets' not in prim:
                    # Export centres each instance at vertex zero. Deform only
                    # the outer ring; bore vertices stay seated on the drum.
                    from core.architecture.ojiya_sarashi import reel
                    radius,other = (LARGE,SMALL)[k],(SMALL,LARGE)[k]
                    vertices = list(reel(radius))[-1][1].vertices.copy()
                    vertices[:,0] = 0
                    vertices[np.linalg.norm(vertices,axis=1)<.4] = 0
                    prim['targets'] = [dict(POSITION=accessor(vertices*(other/radius-1),'VEC3'))]
                    mesh['weights'] = [0.0]
                bind(bolt,'weights',weights[k])
            for n in children:
                mat = np.array(nodes[n]['matrix']).reshape(4,4).T
                mat[:3,3] -= p
                mat[:3] = rest.T@mat[:3]
                nodes[n]['matrix'] = mat.T.flatten().tolist()
                if k!=2:
                    del nodes[n]["matrix"]
                    nodes[n]["translation"] = mat[:3,3].tolist()
            nodes.append(dict(children=children,translation=p.tolist(),rotation=rotation))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(root='b65728',horn='f7b253',peg='b31a14',socket='168487',snow='e1efff',
                  indigo='173875',linen='fff3cf',bleach='96bdd4',web='fce5aa',bolt='fff4dc',
                  journal='48303d',rim='992418',ray='ffcb45',gilt='ffbd42',hashira='a3391f')
    path = OUT/'ojiya_sarashi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.61,-1],[0,6,-7],122,None),
             ('interior',[1,.63,-.7],[28,1.7,0],12,None),
             ('section',[0,0,-1],[0,13,0],112,(2,0)),
             ('joinery',[1,.43,-.65],[29.5,1.36,-4],3.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (roles=='board') | ((x<30)&(x>21)&(abs(z)<6)&(y<4))
        if i==3:
            keep = (abs(x-29.5)<.31)&np.isin(roles,['root','horn','peg','socket','journal'])&(abs(z+4)<1.1)
            tri[roles=='peg'] += [0,0,-.86]
            tri[roles=='horn'] += [0,.66,0]
            tri[roles=='socket'] += [0,1,0]
            tri[roles=='journal'] += [.85,1,0]
            return keep
        return y>-2
    compare('ojiya_sarashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
