"""python -m scripts.kanazawa_hana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_hana import members, groups, motion, RAYS, BASE
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Winter bloom'
        t = np.linspace(0,8,385)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        stock = [(p,len(parts)) for p,parts in groups()]
        start = len(ids)-sum(n for _,n in stock)
        moved = set()
        for j,(p,n) in enumerate(stock):
            bay,i = divmod(j,1+2*RAYS)
            h,b,s = motion(t,bay)
            children = [ids[k] for k in range(start,start+n)]
            start += n
            moved.update(children)
            pivot = p+[0,h[0] if not i%2 else 0,0]
            for k in children:
                mat = nodes[k]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            idx = len(nodes)
            nodes.append(dict(children=children,translation=pivot.tolist()))
            roots.append(idx)
            def track(field,values,kind):
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path=field)))
                anim['samplers'].append(dict(input=clock,output=accessor(values,kind),interpolation='LINEAR'))
            if not i%2:
                track('translation',p+np.column_stack((0*t,h,0*t)),'VEC3')
            if i:
                a = ((i-1)//2)*2*np.pi/RAYS
                theta = b if i%2 else s
                q = (theta-theta[0])/2
                xyz = np.outer(np.sin(q),[np.sin(a),0,-np.cos(a)])
                track('rotation',np.column_stack((xyz,np.cos(q))),'VEC4')
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='edf7ff',ice='538599',pine='125046',hemp='ffcd62',bamboo='a52d24',
                  lap='b75526',peg='ffbd21',table='157574',eye='ed9132',tassel='ed1a24',
                  kawara='222940',lamp='ffe691',red='ad2524',gold='ffd230')
    path = OUT/'kanazawa_hana.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.24,.54,-1],[20,10,-9],141,None),
             ('interior',[.4,.28,-1],[20,11,-26],23,(2,-26)),
             ('section',[-1,.08,0],[0,11,-7],114,(0,-.01)),
             ('joinery',[.63,.86,-1],[20,20,-26],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<8)&(abs(z+26)<8)
        if i==3:
            keep = (abs(x-20)<2)&(abs(z+26)<2)&(y>18)&np.isin(roles,['lap','peg','table','eye'])
            # Displace each complete rail along its short horizontal axis.
            faces = np.flatnonzero(keep&(roles=="lap")).reshape(4,-1)
            for f in faces:
                center = tri[f].mean((0,1))-[20,20,-26]
                axis = np.argmax(abs(center))
                tri[f,:,axis] += .54*np.sign(center[axis])

            tri[keep&(roles=='peg'),:,1] += .98
            tri[keep&np.isin(roles,['table','eye']),:,1] -= .54
            return keep
        return np.ones(len(y),bool)
    compare('kanazawa_hana',tri,rgb,views,filters)


if __name__=='__main__':
    main()
