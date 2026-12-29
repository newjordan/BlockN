"""python -m scripts.suzhou_silk_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suzhou_silk import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        start = None
        for i,(role,m) in enumerate(members()):
            if role in ('shaft','lower','upper','bearing'):
                if start is not None:
                    groups.append((start,i,pivot,kind))
                start = None if role=='bearing' else i
                if role=='shaft':
                    pivot = m.bounds.mean(0)
                kind = role
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Silk shed'
        t = np.linspace(0,4,129)
        a = .32*np.sin(np.pi*t)
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(a)
        spin = accessor(np.column_stack([np.sin(a/2),zero,zero,np.cos(a/2)]),'VEC4')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,pivot,kind in groups:
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            target,out = 'rotation',spin
            if kind!='shaft':
                r = -.58 if kind=='lower' else .58
                delta = np.column_stack([zero,-r*np.sin(a),r*(np.cos(a)-1)])
                target,out = 'translation',accessor(delta+pivot,'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='STEP'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'loom groups')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shaft='a44221',arm='177472',peg='ffb618',wrist='ffb618',eye='c24921',
                  jade='168882',silk='ffd563',treadle='de7325',column='af2319',dou='ffc53c',
                  gong='ba3121',tile='48586b',ink='27374b',canal='4e9ba0',bank='a19888',
                  floor='ce9157',crest='ed9421',ridge='b34927',cap='bf361c',stile='ac4716')
    path = OUT/'suzhou_silk.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.51,.55,-1],[0,10,0],164,None),
             ('interior',[1,.5,-.75],[0,6,0],10,None),
             ('section',[.04,.02,-1],[0,12,0],30,None),
             ('joinery',[.54,.81,-1],[0,5,0],3.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return ((abs(x)<5.6)|(roles=="floor"))&(abs(z)<4)&(y<10)
        if i==2:
            return (abs(x)<12)&(((z>-2)&(z<8))|(roles=="span"))
        if i==3:
            keep = (abs(x)<1.5)&(abs(z)<2)&np.isin(roles,['arm','shaft','peg','journal','wrist','treadle'])
            tri[roles=='peg'] += [0,1.14,0]
            tri[np.isin(roles,['arm','wrist','treadle'])] += [0,.51,0]
            return keep
        return np.ones(len(x),bool)
    compare('suzhou_silk',tri,rgb,views,filters)


if __name__=='__main__':
    main()
