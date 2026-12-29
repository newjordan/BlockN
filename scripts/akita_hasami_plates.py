"""python -m scripts.akita_hasami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akita_hasami import SITES, members, groups, motion
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(ice='aecce6',snow='fafcff',beni='cf2917',light='fff2ad',amber='ff9825',
                  peg='ffbe24',wheel='733416',boss='174270',ink='26203a',hinoki='e09640')
    export(path,members,emission={'amber':[1,.22,.02],'light':[.72,.47,.13]})

    def populate(doc,nodes,ids,anim,accessor):
        t = np.arange(481)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        stock = list(groups())
        start = len(ids)-len(SITES)*sum(len(parts) for _,_,parts in stock)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for j in range(len(SITES)):
            for s,k,parts in stock:
                kids = [ids[i] for i in range(start,start+len(parts))]
                start += len(parts)
                p,a = motion(j,t,s,k)
                tracks = {'translation':p}
                if a is not None and s:
                    tracks['rotation'] = np.column_stack((np.zeros((len(t),2)),np.sin(a/2),np.cos(a/2)))
                for i,(_,m) in zip(kids,parts):
                    # Mesh data was baked in the initial pose; undo that rotation.
                    b = -a[0] if a is not None else 0
                    c,h = np.cos(b),np.sin(b)
                    nodes[i]['matrix'] = [c,h,0,0,-h,c,0,0,0,0,1,0,*m.vertices[0].tolist(),1]
                parent = dict(children=kids)
                for key,values in tracks.items():
                    out = accessor(values,'VEC'+str(values.shape[1]))
                    anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
                    anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                    parent[key] = values[0].tolist()
                roots.append(len(nodes))
                nodes.append(parent)
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'akita_hasami.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.44,-1],[20,11,-10],144,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[-1,.05,0],[20,12,-10],112,(0,0)),
             ('joinery',[.48,.37,-1],[20,3.3,-36],13,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==3:
            keep = (abs(x-20)<5.8)&(abs(z+36)<3)&np.isin(roles,['peg','wheel','boss','beni','hinoki'])&(y<7)
            for role,d in [('beni',.65),('hinoki',-.65)]:
                tri[keep&(roles==role),:,2] += d
            mask = keep&np.isin(roles,['wheel','boss'])
            tri[mask,:,2] += np.sign(z[mask]+36)[:,None]*1.45
            return keep
        return np.ones(len(x),bool)
    compare('akita_hasami',tri,rgb,views,filters)


if __name__=='__main__':
    main()
