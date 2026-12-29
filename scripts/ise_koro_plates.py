"""python -m scripts.ise_koro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ise_koro import members, groups as groups_spec, stroke
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('trunk','roller'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Koro'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for group,(i,p,_) in zip(groups,groups_spec(),strict=True):
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            def channel(kind,data):
                out = accessor(data,'VEC3' if kind=='translation' else 'VEC4')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            rolling = p[1]>0
            dx = stroke(time,i)/ (2 if rolling else 1)
            channel('translation',p+np.outer(dx,[1,0,0]))
            if rolling:
                half = -dx/.8
                channel('rotation',np.column_stack([np.zeros((len(time),2)),np.sin(half),np.cos(half)]))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='dc984e',mune='913725',gold='ffce48',reed='b78448',rush='946536',
                  straw='c89552',panel='ffe0a4',gable='ebbe7b',column='b66632',pale='efcb96',
                  rail='af6a33',chigi='ffdb9a',billet='dfab67',cap='46352b',dais='ac4921')
    COLORS.update(way='bd9361',gravel='889488',skid='a44521',drive='ffc126',stretcher='16857b',
                  binding='f8cd7c',stripe='ffc126',roller='593422',bed='e69d40',trunk='d8984e',seal='cb361d',white='fff4d9',beni='c23422',
                  crest='ffb428',boot='252c31',shide='fffcf0',court='c1b59f',hashira='c74b29')
    path = OUT/"ise_koro.glb"
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.29,.68,-1],[0,5,-12],132,None),
             ('interior',[.48,.48,-1],[27,8,0],29,None),
             ('section',[.22,.28,-1],[10,2,-41],17,(2,-41)),
             ('joinery',[.62,.88,-1],[10,1.6,-41],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-27)<15)&(abs(z)<12)&~np.isin(roles,['reed','rush','straw','taruki','billet','cap','chigi','gold','panel','gable','pale','rail'])
        if i==2:
            return (abs(x-10)<10)&(abs(z+41)<4)
        if i==3:
            keep = (abs(x-10)<2.2)&(abs(z+41)<3)&np.isin(roles,['skid','drive','stretcher'])
            tri[roles=='drive'] += [0,1.3,0]
            tri[roles=='stretcher'] += [0,0,-.9]
            return keep
        return y>-1
    compare('ise_koro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
