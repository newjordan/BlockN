"""python -m scripts.suwa_nobori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suwa_nobori import members, SITES, TIP, angle, base
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for n,(r,m) in enumerate(members()):
            if r in ('heel','eye'):
                groups.append([])
            if groups:
                groups[-1].append(n)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Raising'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==2*len(SITES)
        for j,group in enumerate(groups):
            i,b = divmod(j,2)
            origin = base(i)+b*TIP
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-origin).tolist()
            a = angle(i,time)*(.5-b)
            q = np.column_stack([np.zeros((193,2)),np.sin(a),np.cos(a)])
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            (nodes[-1]['children'] if b else roots).append(len(nodes))
            nodes.append(dict(children=children,translation=(TIP if b else origin).tolist(),rotation=q[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    COLORS.update(fir='ba6231',head='933526',straw='ffdc85',deck='d8b58b',lake='165181',sun='c92719',
                  silk='fff9df',seat='b05327',lid='ef9838',arbor='ffce52',journal='147572',heel='88331e')
    path = OUT/'suwa_nobori.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.46,-1],[0,7,-10],118,None),
             ('interior',[-.43,.28,-1],[0,9,-3],23,(2,-4)),
             ('section',[0,0,-1],[19,10,-26],38,(2,-26)),
             ('joinery',[.57,.52,-1],[11,-1,-50],9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z<10)&(z>-12)&(y<17)&(abs(x)<10)&~np.isin(roles,['board','baluster','rail'])
        if i==2:
            return (x>0)&(abs(z+26)<4)
        if i==3:
            keep = (x>0)&(abs(z+50)<3)&np.isin(roles,['arbor','heel','seat','lid','journal'])
            tri[roles=='lid'] += [0,2,0]
            for s in (-1,1):
                tri[np.isin(roles,['seat','lid'])&((z+50)*s>0)] += [0,0,s*1.2]
            return keep
        return y>-8
    compare('suwa_nobori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
