"""python -m scripts.takayama_rei_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_rei import members, SITES, NECK
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='mask' or (r=='rocker' and (not groups or len(groups)%2==0)):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Ripple bow'
        time = np.linspace(0,10,241)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==2*len(SITES)
        for j,group in enumerate(groups):
            i,k = divmod(j,2)
            p = np.add(SITES[i],[0,k*NECK,0])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            u = np.clip((np.minimum(time,10-time)-i*.45-k*.22)/2,0,1)
            a = -np.deg2rad(9 if k else 22)*u*u*(3-2*u)
            zero = np.zeros_like(a)
            out = accessor(np.column_stack([np.sin(a),zero,zero,np.cos(a)]),'VEC4')
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            (nodes[-1]['children'] if k else roots).append(len(nodes))
            nodes.append(dict(children=children,translation=[0,NECK,0] if k else p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mat='dac381',tier='9e572d',court='b1a38b',sole='c18143',lug='df9b52',rocker='ab3826',bush='216866',
                  pin='efbb41',red='c53223',gold='f7b73a',blue='325684',jade='208778',
                  indigo='233651',cream='fff2d3',mask='ffe1bc',hair='241e28',hand='fbd2a1',
                  silk='da6225',collar='fff0c8',rim='392633',stalk='ca7436')
    path = OUT/'takayama_rei.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.42,.41,-1],[0,9,8],119,None),
             ('interior',[.6,.72,-1],[0,7,14],24,(2,9.8)),
             ('section',[.18,.1,-1],[0,8,0],19,(2,-.15)),
             ('joinery',[.63,.52,-1],[.78,9.73,0],3.85,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z>7)&(y<14.9)&~np.isin(roles,['indigo','cream','court'])
        if i==2:
            return (abs(x)<5)&(abs(z)<4)&(y>0)
        if i==3:
            keep = (x>0)&(abs(z)<.5)&np.isin(roles,['sole','lug','pin','rocker','bush','stalk'])
            for r,d in [('sole',-.26),('rocker',.6),('stalk',.6),('bush',.12)]:
                tri[keep&(roles==r),:,1] += d
            for r,d in [('lug',.24),('pin',.84)]:
                mask = keep&(roles==r)
                tri[mask,:,0] += d*(np.sign(x[mask]-.78)[:,None] if r=='lug' else 1)
            return keep
        return y>-1
    compare('takayama_rei',tri,rgb,views,filters)


if __name__=='__main__':
    main()
