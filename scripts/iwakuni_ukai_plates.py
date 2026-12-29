"""python -m scripts.iwakuni_ukai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iwakuni_ukai import members, SITES, TIP, angle, base
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for n,(r,m) in enumerate(members()):
            if r=='eye' or (r=='boom' and (not groups or len(groups)%2==0)):
                groups.append([])
            if groups:
                groups[-1].append(n)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'River fires'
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
    COLORS.update(water='24596b',lamp='ffae38',boom='ed923e',bush='2ba59b',spindle='b22616',
                  pillow='934c23',wing='141a2d',neck='15182a',bill='ffc341',fire='ffec69',ember='ff4607',
                  strake='974728',mast='cf7541',cage='311921',hoop='472720',paper='fff6df')
    path = OUT/'iwakuni_ukai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.83,.48,-1],[0,7,-6],213,None),
             ('interior',[.48,.26,-1],[30,17,-14],41,(2,-15)),
             ('section',[0,0,-1],[0,-2,-32],15,(2,-32)),
             ('joinery',[.42,.54,-1],[0,-.8,-32],4.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-30)<10)&(z<-6)&(z>-23)&(y>0)&~np.isin(roles,['paper','kawara','water','runner','tie'])
        if i==2:
            return (abs(x)<8)&(abs(z+32)<2)&(roles!='water')
        if i==3:
            keep = (abs(x)<4)&(abs(z+32)<2)&np.isin(roles,['boom','spindle','pillow','bush'])
            tri[roles=='pillow'] += [0,1.3,0]
            tri[roles=='spindle'] -= [0,0,2.35]
            for s in (-1,1):
                tri[(roles=='boom')&((z+32)*s>0)] += [0,0,s*.68]
            return keep
        return np.ones(len(x),bool)
    compare('iwakuni_ukai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
