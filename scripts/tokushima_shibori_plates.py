"""python -m scripts.tokushima_shibori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokushima_shibori import members, groups as groups_spec, angle, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('rocker','batten'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Shibori'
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
            a = angle(time,i)
            arm = p[0]-SITES[i][0]
            if arm:
                channel('translation',p+arm*np.column_stack([np.cos(a)-1,np.sin(a),np.zeros_like(a)]))
            else:
                half = a/2
                channel('rotation',np.column_stack([np.zeros((len(time),2)),np.sin(half),np.cos(half)]))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(soseki='aea28d',hashira='89442a',nuki='ce7340',sashihijiki='ad4421',
                  masu='ffc076',makito='cd783c',keta='e0a259',bar='56332b',nio='c04b2c',
                  gold='ffd54b',hair='29222a',skirt='476861',dais='b59672',fascia='e3b987')
    COLORS.update(rocker='cf5628',socket='ffb739',standard='ac6230',square='ffbb26',axle='228f86',
                  batten='ffc749',rice='fff6df',ai='112e64',sky='2672ab',bath='12254b',stave='b97d4b',
                  band='39292b',deck='d5b887',weight='403025',gravel='918c79',pad='938d85')
    path = OUT/"tokushima_shibori.glb"
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.54,-1],[0,8,-12],122,None),
             ('interior',[-.34,.28,-1],[0,12,0],38,(2,-4.4)),
             ('section',[.68,.32,-1],[0,3.5,-33],14,(2,-33)),
             ('joinery',[.65,.65,-1],[0,6.4,-33],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<17)&(abs(z)<11)&~np.isin(roles,['bar','kawara','taruki','fascia'])
        if i==2:
            return (abs(x)<7)&(abs(z+33)<3)
        if i==3:
            keep = (abs(x)<4)&(abs(z+33)<2)&np.isin(roles,['standard','square','axle','rocker'])
            for role,d in [('standard',.65),('square',1.55)]:
                for sign in (-1,1):
                    tri[(roles==role)&((z+33)*sign>0)] += [0,0,sign*d]
            return keep
        return y>-1
    compare('tokushima_shibori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
