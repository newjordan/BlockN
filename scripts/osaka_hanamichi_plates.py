"""python -m scripts.osaka_hanamichi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_hanamichi import members, platform, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def wave(t,j):
    delay = (j//2 if j%2 else 9-j//2)*.42
    return 1.2*(1-np.cos(np.pi*np.clip((6-abs(t-6)-delay)/2,0,1)))


def build(path):
    export(path,members,emission={'lamp':[1,.46,.12]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Crossing waves'
        t = np.linspace(0,12,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        count = len(list(platform()))
        start = len(ids)-count*len(SITES)
        for j in range(len(SITES)):
            children = [ids[i] for i in range(start,start+count)]
            start += count
            moved.update(children)
            roots.append(len(nodes))
            nodes.append(dict(children=children))
            data = np.column_stack((0*t,wave(t,j),0*t))
            anim['channels'].append(dict(sampler=j,target=dict(node=roots[-1],path='translation')))
            anim['samplers'].append(dict(input=clock,output=accessor(data,'VEC3'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='35334c',lacquer='202437',tiger='ffbf34',tail='e98736',jaw='ad492a',
                  gib='21baac',wall='754027',back='ce925b',lamp='ffe187',red='d53726',jade='177876',maple='edbc79')
    path = OUT/'osaka_hanamichi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.58,-1],[0,14,-31],135,None),
             ('interior',[-.6,.37,-1],[4.5,4.3,-52],12,(2,-52)),
             ('section',[1,.12,0],[0,5,-55],73,(0,4.5)),
             ('joinery',[-.91,.62,-.55],[7.25,2.85,-53.95],8,None)]
    x,y,z = tri.mean(1).T
    mobile = np.isin(roles,[r for r,_ in platform()])&(z<-25)&(abs(x)<8)
    for j,(a,b) in enumerate(SITES):
        tri[mobile&(abs(x-a)<3.1)&(abs(z-b)<3),:,1] += wave(3,j)
    def filters(i):
        if i==1:
            return (abs(x-4.5)<3.5)&(abs(z+52)<3)
        if i==2:
            return (abs(x)<8)&(z<-25)
        if i==3:
            keep = (abs(x-7.3)<.6)&(abs(z+53.95)<.8)&np.isin(roles,['tail','back','wall','jaw','gib'])
            for role,d in [('jaw',.32),('gib',.72),('wall',1.1)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+53.95)
            tri[keep&(roles=='back'),:,0] += .7
            return keep
        return np.ones(len(x),bool)
    compare('osaka_hanamichi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
