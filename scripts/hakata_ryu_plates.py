"""python -m scripts.hakata_ryu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakata_ryu import fixed, chains
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(rootrail='eaab58',rootfork='c73219',water='39778b',sole='85532c',strake='b86938',beni='cf2421',indigo='183d77',jade='008978',gold='ffc042',ivory='fff9e1',ink='162039',cheek='c73219',spine='eaab58',mast='9e4a26',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36',collar='79bbb3')
    t = np.arange(601)/60
    tracks = []
    def local():
        yield from fixed()
        for k,p,a,parts in chains(t):
            stock = list(parts)
            tracks.append((k,p,a,len(stock)))
            yield from stock
    export(path,local,emission={'lantern':[1,.26,.01]})

    def populate(doc,nodes,ids,anim,accessor):
        clock = accessor(t[:,None],'SCALAR')
        first = len(ids)-sum(row[-1] for row in tracks)
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for i in range(first,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for k,p,a,n in tracks:
            children = [ids[i] for i in range(first,first+n)]
            first += n
            q = np.column_stack([0*t,0*t,np.sin(a/2),np.cos(a/2)])
            (nodes[-1]['children'] if k else roots).append(len(nodes))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(dict(children=children,translation=p,rotation=q[0].tolist()))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'hakata_ryu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.28,.53,-1],[21,9,-12],163,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.13,.14,-1],[22,4,-20],27,None),
             ('joinery',[-.59,.42,-1],[19.24,6.32,-20],4.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (x>8)&(x<35)&(z>-20.4)&(z<-17)&(roles!='water')&((x>30)|~np.isin(roles,['jade','indigo','beni','gold']))
        if i==3:
            keep = (x>17.7)&(x<21)&(abs(z+20)<.4)&np.isin(roles,['rootrail','rootfork','collar','button','peg'])
            for role,d in [('collar',.17),('rootfork',.46),('button',.82)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+20)
            return keep
        return np.ones(len(x),bool)
    compare('hakata_ryu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
