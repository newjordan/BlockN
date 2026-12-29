"""python -m scripts.tokushima_some_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokushima_some import members, SITES, LOW, pose
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shaft' or groups and r=='ai' and (prev=='tooth' or len(groups[-1])==56):
                groups.append([])
            if groups:
                groups[-1].append(i)
            prev = r
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Indigo'
        time = np.linspace(0,14,281)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        it = iter(groups)
        for x,z,n in SITES:
            travel = time*(2*n+20)/14
            for j in range(-2,2*n+20):
                children = [ids[k] for k in next(it)]
                moved.update(children)
                if j<0:
                    y,d,a = LOW+(j+2)*.2*n+0*time,0*time,travel*np.pi/10
                else:
                    y,d,a,stretch = pose(n,j+travel)
                    a = np.unwrap(a)
                pos = np.column_stack([0*time,y,z+d])
                q = np.column_stack([np.sin(a/2),0*time,0*time,np.cos(a/2)])
                # Undo rest rotation on already oriented, instanced meshes by
                # adding an inverse rest parent below the animated transform.
                for k in children:
                    mat = nodes[k]['matrix']
                    mat[12:15] = (mat[12:15]-pos[0]).tolist()
                inv = q[0].copy()
                inv[0] *= -1
                nodes.append(dict(children=children,rotation=inv.tolist()))
                tracks = {'rotation':q}
                if j>=0:
                    tracks.update(translation=pos,scale=np.column_stack([np.ones_like(y),stretch,np.ones_like(y)]))
                for kind,v in tracks.items():
                    out = accessor(v,'VEC4' if kind=='rotation' else 'VEC3')
                    anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
                    anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                roots.append(len(nodes))
                nodes.append(dict(children=[len(nodes)-1],translation=pos[0].tolist(),rotation=q[0].tolist()))
        assert next(it,None) is None
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ai='184486',resist='fff3cf',link='a84c20',pin='ffc856',standard='bd6038',wedge='ffb113',
                  foot='edac61',journal='167070',plinth='807566',bath='15234c',vat='683f28',tooth='fea641',hashira='a23820')
    path = OUT/'tokushima_some.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.48,-1],[0,10,3],100,None),
             ('interior',[.57,.15,-1],[0,7,0],18,(2,-4)),
             ('section',[-1,0,0],[0,12,0],30,(0,1)),
             ('joinery',[1,.55,-.66],[0,.93,0],3.9,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<14)&(y<16)
        if i==2:
            return (abs(x)<15)&((y>15)|(abs(z)>2)|(x<2.63))
        if i==3:
            keep = (abs(x)<.4)&np.isin(roles,['standard','foot','wedge','journal'])&(y<3)
            tri[roles=='wedge'] += [0,.62,0]
            tri[roles=='journal'] += [.62,0,0]
            return keep
        return y>-2
    compare('tokushima_some',tri,rgb,views,filters)


if __name__=='__main__':
    main()
