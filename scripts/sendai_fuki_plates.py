"""python -m scripts.sendai_fuki_plates [--reload]"""
import sys
import numpy as np
from trimesh.transformations import rotation_matrix
from core.architecture.sendai_fuki import members, SITES, yaw, DYES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='axle':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Milky Way gust'
        t = np.linspace(0,8,193)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        depth = np.repeat(np.linspace(0,1,13),4)
        shapes = [dict(POSITION=accessor(np.column_stack([d,0*d,0*d]),'VEC3'))
                  for d in (.58*depth**2,.27*depth*np.sin(2*np.pi*depth))]

        def track(node,key,data,kind):
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=node,path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))

        for i,(p,group) in enumerate(zip(SITES,groups,strict=True)):
            w = yaw(i,t)
            inv = rotation_matrix(-w[0],[0,1,0])
            inv[:3,3] = -inv[:3,:3] @ p
            children = [ids[n] for n in group]
            moved.update(children)
            phase = t*np.pi/4
            gust = (1-np.cos(phase))/2
            keys = np.column_stack([gust*(.7+.3*np.cos(phase-i)),gust*np.sin(3*phase-i)])
            for n in children:
                node = nodes[n]
                mat = np.reshape(node['matrix'],(4,4)).T
                node['matrix'] = (inv @ mat).T.flatten().tolist()
                if node['name'].split('.')[1] in DYES:
                    del node['matrix']
                    node['translation'] = (inv @ mat)[:3,3].tolist()
                    node['rotation'] = [0,-np.sin(w[0]/2),0,np.cos(w[0]/2)]
                    mesh = doc['meshes'][node['mesh']]
                    mesh['primitives'][0]['targets'] = shapes
                    mesh['weights'] = [0,0]
                    track(n,'weights',keys.reshape(-1,1),'SCALAR')
            q = np.column_stack([0*w,np.sin(w/2),0*w,np.cos(w/2)])
            roots.append(len(nodes))
            track(len(nodes),'rotation',q,'VEC4')
            nodes.append(dict(children=children,rotation=q[0].tolist(),translation=p))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='08bea3',rose='ff5696',saffron='ffb725',indigo='6052ce',snow='fff9e2',
                  scarlet='ee381e',canal='448790',hoop='ffb113',tail='dc2822',gilt='ffc429',
                  deck='c79052',mast='ad341d',rail='ec4625',bearing='edaa5b',cheek='b35226',
                  axle='553225',stop='16928d',brace='dd9652')
    path = OUT/'sendai_fuki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.6,-1],[0,10,0],100,None),
             ('interior',[.96,.19,-.32],[2,16,0],22,(0,10)),
             ('section',[.18,.26,-1],[0,12,-14],32,(2,-14.5)),
             ('joinery',[.65,.5,-1],[0,22,-14],3.8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(z)<4)&(abs(x)<23)&(y>10)
        if i==2:
            return (z<-10)&(abs(x)<14)&(y>0)
        if i==3:
            keep = (abs(x)<1.8)&(abs(z+14)<2.6)&(y>20.9)&~np.isin(roles,DYES)
            for role,d in [('stop',.32),('spar',.49),('tail',.49),('gilt',.49),('spoke',-.48),('hoop',-.48)]:
                mask = keep&(roles==role)
                tri[mask,:,1] += np.sign(y[mask,None]-22)*abs(d)
            tri[keep&(roles=='cheek'),:,2] += .38*np.sign(z[keep&(roles=='cheek'),None]+14)
            return keep
        return y>-1
    compare('sendai_fuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
