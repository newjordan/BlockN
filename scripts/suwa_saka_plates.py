"""python -m scripts.suwa_saka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suwa_saka import members, BASIS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = [[],[]]
    def stream():
        moving = False
        for i,(role,m) in enumerate(members()):
            if role=='runner':
                moving = True
            if moving:
                groups[int(role in ('dog','key','backkey'))].append(i)
            if role=='trunk':
                moving = False
            yield role,m
    export(path,stream,emission={'lamp':[1,.35,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Release / haul six teeth / seat'
        t = np.linspace(0,8,129)
        clock = accessor(t[:,None],'SCALAR')
        advance = 3-3*np.cos(np.pi*np.clip((t-1)/6,0,1))
        lift = .4*np.minimum(1,np.minimum(t,8-t))
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,group in enumerate(groups):
            children = [ids[j] for j in group]
            moved.update(children)
            delta = np.column_stack([0*t,i*lift,advance])@BASIS
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=accessor(delta,'VEC3'),interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='78664a',bank='817765',summit='afa187',rail='59352b',rack='ce924e',
                  trunk='ffce88',binding='8f391e',mast='be321a',lamp='ffbc53',mat='c7ac60',
                  gilt='ffbc45',boss='dc4220',paper='ffe8ac',column='b73119',guide='227677',key='ffa634',backkey='ffe270',dog='c44821',
                  runner='67281a',cheek='cb6022',onbashira='e5af67',kawara='334552')
    path = OUT/'suwa_saka.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    pivot = np.array([7.15,.7,10])@BASIS
    views = [('exterior',[.62,.5,-1],[0,25,65],139,None),
             ('interior',[.45,.33,-1],[0,40,103],42,None),
             ('section',[1,0,0],[5,7,13],21,None),
             ('joinery',[.76,.55,-1],pivot,4.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return np.isin(roles,['plinth','board','approach','dais','altar','altarleg']) | ((z>100)&(abs(x)<15)&(y<48)&~np.isin(roles,['summit','kawara','taruki','fascia','paper']))
        if i==2:
            return (z<25)&(x>1)&(tri[:,:,0].min(1)<5.01)&(roles!='earth')
        if i==3:
            keep = (abs(x-7.15)<.8)&(abs(y*5/13+z*12/13-10)<.75)&np.isin(roles,["guide","key","backkey","dog","rack"])
            for role,delta in [('guide',[0,-.44,0]),('dog',[0,.38,0]),('key',[.91,.38,0]),('backkey',[-.91,.38,0]),('rack',[0,-.6,0])]:
                tri[roles==role] += delta@BASIS
            return keep
        return np.ones(len(x),bool)
    compare('suwa_saka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
