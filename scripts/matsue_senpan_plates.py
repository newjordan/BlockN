"""python -m scripts.matsue_senpan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_senpan import members, boat, leaf, LEAVES, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={'gilt':[.55,.28,.03]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,12,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        fixed,size = len(list(boat())),len(list(leaf(0)))
        start = len(ids)-len(SITES)*(fixed+size*len(LEAVES))
        moved = {ids[j] for j in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        def channel(children,key,values,kind):
            idx = len(nodes)
            nodes.append(dict(children=children,**{key:values[0].tolist()}))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(values,kind),interpolation='LINEAR'))
            return idx
        for j,p in enumerate(SITES):
            def take(n):
                nonlocal start
                group = [ids[i] for i in range(start,start+n)]
                start += n
                for i in group:
                    mat = nodes[i]['matrix']
                    mat[12:15] = (np.array(mat[12:15])-p).tolist()
                return group
            hull = take(fixed)
            phase = np.pi*t/6
            for k in LEAVES:
                angle = .1*k*(.59+.41*np.cos(phase+.45*(j-4)))
                zeros = np.zeros_like(t)
                q = np.column_stack((zeros,zeros,np.sin(angle),np.cos(angle)))
                hull.append(channel(take(size),'rotation',q,'VEC4'))
            travel = p+np.column_stack((5*np.sin(phase),.12*np.sin(3*phase+j),.4*np.sin(2*phase)))
            roots.append(channel(hull,'translation',travel,'VEC3'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(canal='237e92',paper='fff0cf',sun='d42338',gilt='ffbc30',spoke='502234',
                  hull='b64427',wale='241937',deck='df9961',shaft='ffc141',bush='148184',
                  cheekpost='aa5428',heel='cb2937')
    path = OUT/'matsue_senpan.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.51,-1],[20,9,1],119,None),
             ('interior',[.58,.62,-1],[20,3.5,-26],13,(2,-26)),
             ('section',[0,.03,-1],[19,14,0],68,(2,0)),
             ('joinery',[1,.43,-.68],[20,2.45,-26],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<5.9)&(abs(z+26)<2)&(roles!='canal')
        if i==3:
            keep = (abs(x-20)<1)&(abs(z+26)<1)&np.isin(roles,['shaft','bush','cheekpost','heel'])
            mask = keep&(roles=='cheekpost')
            tri[mask,:,2] += .88*np.sign(z[mask,None]+26)
            tri[keep&(roles=='shaft'),:,1] += 1.18
            tri[keep&(roles=='bush'),:,1] -= .8
            return keep
        return np.ones(len(x),bool)
    compare('matsue_senpan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
