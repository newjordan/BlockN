"""python -m scripts.kanazawa_aya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_aya import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(jaw='d84722',cheek='eb9535',key='ffda47',shaft='63352a',pin='ffb52d',slot='ea8227',bearing='ad3821',eye='e5bc77',drop='bd5429',lath='ee9839',rose='ed2a52',azure='16bedd',gold='ffb933',indigo='1a2554',lantern='ff942a',boat='ff9c0c',spool='fffacc',post='a9391a',reel='cc6228',court='847a6f')
    export(path,members,emission={'lantern':[1,.27,.02]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Eight shuttle passes'
        t = np.arange(601)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        tracks = list(groups(t))
        counts = [sum(1 for _ in parts()) for *_,parts in tracks]
        start = len(ids)-sum(counts)
        moved = set()
        def drive(key,data):
            output = accessor(data,'VEC4' if key=='rotation' else 'VEC3')
            nodes[-1][key] = data[0].tolist()
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes)-1,path=key)))
            anim['samplers'].append(dict(input=clock,output=output,interpolation='LINEAR'))
        for (site,pivot,a,delta,scale,_),n in zip(tracks,counts):
            p = np.add(site,pivot)
            kids = [ids[i] for i in range(start,start+n)]
            start += n
            moved.update(kids)
            for i in kids:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            roots.append(len(nodes))
            nodes.append(dict(children=kids,translation=p.tolist()))
            if a is not None:
                drive('rotation',np.column_stack((0*t,0*t,np.sin(a/2),np.cos(a/2))))
            if delta is not None:
                drive('translation',delta+p)
            if scale is not None:
                drive('scale',np.column_stack((scale,1+0*t,1+0*t)))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'kanazawa_aya.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.44,-1],[19,12,-11],140,None),
             ('interior',[.62,.54,-1],[20,14,-32],21,(2,-35)),
             ('section',[.18,.19,-1],[20,14,-32],13,None),
             ('joinery',[.45,.38,-1],[20,17,-34.6],5.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<17)&(y>=9)&(y<18)&(z<-25)
        if i==2:
            return (abs(x-20)<5.5)&(abs(z+32)<3.35)&(y>10)&(y<18)
        if i==3:
            keep = (abs(x-20)<3)&(y>15)&(y<19)&((z<-31)|(roles=='shaft'))&np.isin(roles,['shaft','key','cheek','jaw','pin','slot','axle'])
            for role,d in [('cheek',.62),('jaw',-.62)]:
                tri[keep&(roles==role),:,1] += d
            tri[keep&(roles=='key'),:,2] -= .85
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_aya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
