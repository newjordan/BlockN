"""python -m scripts.nagasaki_suwa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_suwa import COUNT, dance, pavilion
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path,count=COUNT):
    groups = [[] for _ in range(count*2)]
    def stream():
        for i,(n,role,m) in enumerate(dance(count)):
            if n>=0:
                groups[n].append(i)
            yield role,m
        yield from pavilion()
    export(path,stream,emission={'lamp':[1,.25,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,12,129)
        clock = accessor(t[:,None],'SCALAR')
        moved = {ids[i] for g in groups for i in g}
        roots = doc['scenes'][0]['nodes']
        roots[:] = [i for i in roots if i not in moved]
        parent = roots
        origin = np.zeros(3)
        for n,g in enumerate(groups):
            j,a = divmod(n,2)
            pivot = np.array([6*j-48+2*a,5,0])
            children = [ids[i] for i in g]
            for k in children:
                mat = nodes[k]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            phase = t*np.pi/6-j*np.pi/2+a*np.pi/2
            theta = (.26 if not a else .14)*np.sin(t*np.pi/12)**2*(np.sin(phase)-(np.cos(phase) if j else 0))
            # Final pair bows independently; four complete body waves otherwise cancel.
            if j==count-1:
                theta += (.29 if not a else .17)*np.sin(t*np.pi/12)**2*np.sin(phase)
            q = np.zeros((len(t),4))
            q[:,1+a],q[:,3] = np.sin(theta/2),np.cos(theta/2)
            parent.append(len(nodes))
            anim['channels'].append(dict(sampler=n,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(dict(name=f'axis{n}',children=children,translation=(pivot-origin).tolist()))
            parent,origin = children,pivot
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='11867c',sea='34c6b2',gold='ffb832',flame='e43717',ivory='ffffca',ink='251e29',
                  mat='d59a5b',lamp='ff7734',red='b83421',fork='ad421b',tongue='e89749',pin='53342a',
                  tail='69342a',key='ffc239',cross='1a9185',spine='cf873e',kawara='334668')
    path = OUT/'nagasaki_suwa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.32,-1],[0,12,0],130,None),
             ('interior',[.72,.26,-1],[39,6,0],24,None),
             ('section',[1,0,0],[0,14,0],49,None),
             ('joinery',[.54,.61,-1],[1,5,0],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (x>15)&(y<10)&(z>-7)
        if i==2:
            return ((x<0)&(x>-22)&~np.isin(roles,["sill","ishi"])) | np.isin(roles,["sill","ishi"])
        if i==3:
            keep = (x>-1)&(x<3)&np.isin(roles,['fork','tongue','pin','tail','key','cap','cross'])
            for axis,d in [(x<1,[0,1,0]),(x>1,[0,0,1])]:
                for r,k in [('pin',.87),('cap',.87),('tail',.87),('key',-.43)]:
                    tri[keep&axis&(roles==r)] += k*np.array(d)
            tri[keep&(roles=='fork')&(x<1)] -= [.49,0,0]
            tri[keep&(roles=='tongue')&(x>1)] += [.49,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('nagasaki_suwa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
