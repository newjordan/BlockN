"""python -m scripts.hikone_kaidan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hikone_kaidan import members, BAYS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='drum' and (not groups or groups[-1][-1][1]=='nose'):
                groups.append([])
            if groups:
                groups[-1].append((i,role))
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Seal the gallery'
        t = np.linspace(0,8,193)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for j,(group,pivot) in enumerate(zip(groups,BAYS,strict=True)):
            children = [ids[i] for i,_ in group]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            h = (np.pi/2+np.arctan(.75))*(1-np.cos(t*np.pi/4))/4
            q = np.column_stack((np.sin(h),0*t,0*t,np.cos(h)))
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(dict(children=children,translation=pivot,rotation=q[0].tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='38869c',court='b3a588',bank='8b856f',rail='b1301f',pier='773321',
                  string='a52e1c',nose='dd872b',spindle='ffb826',stop='f38129',boss='cc3721',
                  pillow='207774',drum='edb363',keta='912e1e',masu='cc7b39')
    path = OUT/'hikone_kaidan.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.39,.46,-1],[0,15,11],112,None),
             ('interior',[.62,.67,-1],[0,6,2],25,(2,-6)),
             ('section',[-1,.07,-.08],[0,10,0],24,(0,0)),
             ('joinery',[1,.45,-.68],[1.5,5.75,0],3.5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return ((abs(x)<16)|(roles=="board"))&(z<9)&(y<15.1)&~np.isin(roles,["bank","court","lake","approach"])
        if i==2:
            return ((abs(x)<4)|(roles=="board"))&(z<10)&(z>-10)&~np.isin(roles,["bank","court","lake"])
        if i==3:
            keep = np.isin(roles,['boss','drum','spindle','stop','pillow','string','pier'])&(abs(x-1)<1.2)&(np.isin(roles,["string"])|(abs(z)<1))
            tri[keep&(roles=='stop'),:,0] += .86
            tri[keep&np.isin(roles,['pillow','pier']),:,0] += .43
            tri[keep&(roles=='spindle'),:,0] += 1.1
            return keep
        return y>-3
    compare('hikone_kaidan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
