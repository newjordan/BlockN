"""python -m scripts.hakodate_fune_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakodate_fune import GRADE, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    group = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='skid' or group:
                group.append(i)
            yield r,m
    export(path,stream,emission={'lamp':[1,.32,.02]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Launch and recovery'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        children = [ids[n] for n in group]
        moved = set(children)
        roots[:] = [r for r in roots if r not in moved]+[len(nodes)]
        travel = 32*(1-np.cos(t*np.pi/24))
        out = accessor(travel[:,None]*GRADE[:3,2],'VEC3')
        anim['channels'].append(dict(sampler=0,target=dict(node=len(nodes),path='translation')))
        anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        nodes.append(dict(children=children))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(skid='bb5424',key='008581',bolster='f2ba60',sea='448099',lamp='ffaf30',
                  lacquer='272231',indigo='244379',seat='8c4026',gold='ffb930',red='cd301a',
                  paper='fff1d4',mast='b4773f',rib='df9f51',sole='90502f')
    path = OUT/'hakodate_fune.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.12,1.05,-1],[0,12,0],145,None),
             ('interior',[.53,.63,-1],[0,14,-32],24,None),
             ('section',[.01,.04,-1],[0,14,-32],66,(2,-32)),
             ('joinery',[.55,.65,-1],[0,11.5,-34],8.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    local = (tri.mean(1)-GRADE[:3,3])@GRADE[:3,:3]
    def filters(i):
        if i==1:
            return (abs(x)<7)&(abs(z+32)<13)&(local[:,1]<5.44)&(local[:,1]>1.49)
        if i==2:
            return (abs(z+32)<7)|np.isin(roles,["way","sea","ridge","sill"])
        if i==3:
            keep = (abs(local[:,2]+34)<2.01)&np.isin(roles,['skid','bolster','key'])
            tri[roles=='bolster'] += GRADE[:3,1]*.86
            tri[roles=='key'] += GRADE[:3,1]*2.65
            return keep
        return y>-6
    compare('hakodate_fune',tri,rgb,views,filters)


if __name__=='__main__':
    main()
