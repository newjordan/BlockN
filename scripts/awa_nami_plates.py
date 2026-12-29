"""python -m scripts.awa_nami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_nami import members, SITES, TIPS, angle
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for n,(r,m) in enumerate(members()):
            if r in ('rocker','eye'):
                groups.append([])
            if groups:
                groups[-1].append(n)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Dance wave'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==10*len(SITES)
        for j,group in enumerate(groups):
            i,b = divmod(j,10)
            tip = TIPS[b-1] if b else np.zeros(3)
            origin = SITES[i]+tip
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-origin).tolist()
            a = angle(i,time)*(-.5 if b else .5)
            q = np.column_stack([np.zeros((193,2)),np.sin(a),np.cos(a)])
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            if not b:
                parent = len(nodes)
            (nodes[parent]['children'] if b else roots).append(len(nodes))
            nodes.append(dict(children=children,translation=(tip if b else origin).tolist(),rotation=q[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    COLORS.update(sole='ce7826',fork='e6a754',axle='823223',bush='2a9695',rocker='af2421',
                  mat='f8da90',deck='ba9065',sun='ed3822',cream='fff7cb',ink='302336',silk='ff7724',bow='cd3022')
    path = OUT/'awa_nami.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.29,.52,-1],[0,8,8],93,None),
             ('interior',[-1,.34,-.5],[18,9,0],25,(0,14)),
             ('section',[0,0,-1],[0,11,0],56,(2,-1.25)),
             ('joinery',[.64,.53,-1],[0,7,-30],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>11)&(abs(z)<11)&(y<18)&~np.isin(r,['king','purlin'])
        if i==2:
            return abs(z)<3
        if i==3:
            keep = (z<-28)&np.isin(r,['sole','fork','axle','bush','rocker'])
            tri[r=='sole'] -= [0,.68,0]
            for side in (-1,1):
                tri[(r=='fork')&((z+30)*side>0)] += [0,0,side*.83]
            tri[r=='rocker'] += [0,1.15,0]
            return keep
        return y>-1
    compare('awa_nami',tri,rgb,views,filters)


if __name__=='__main__':
    main()
