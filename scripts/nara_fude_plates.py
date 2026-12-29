"""python -m scripts.nara_fude_plates [--reload]"""
import sys
import numpy as np
from trimesh.transformations import rotation_matrix
from core.architecture.nara_fude import members, angles, SITES, L
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='pivot':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Double stroke'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==4*len(SITES)
        for i,(x,z) in enumerate(SITES):
            a,b = angles(i,time)
            base = len(nodes)
            frames = []
            for k,(parent,p,w) in enumerate([(None,[x,0,z],a),(0,[L,0,0],b-a),
                                              (1,[L,0,0],a-b),(0,[2*L,0,0],b-a)]):
                frame = rotation_matrix(w[0],[0,1,0])
                frame[:3,3] = p
                if parent is None:
                    roots.append(base)
                else:
                    frame = frames[parent] @ frame
                    nodes[base+parent]['children'].append(base+k)
                frames.append(frame)
                children = [ids[n] for n in groups[4*i+k]]
                moved.update(children)
                inv = np.linalg.inv(frame)
                for n in children:
                    mat = np.reshape(nodes[n]['matrix'],(4,4)).T
                    nodes[n]['matrix'] = (inv @ mat).T.flatten().tolist()
                q = np.column_stack([0*w,np.sin(w/2),0*w,np.cos(w/2)])
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=base+k,path='rotation')))
                anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
                nodes.append(dict(children=children,rotation=q[0].tolist(),translation=p))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(soseki='868483',lotus='bab8af',hashira='ae4027',masu='db9951',
                  hijiki='ae4027',makito='edc584',kanawa='ba522c',ari='be542c',
                  rail='ce4020',baluster='db6632',lattice='954226',komisen='ffcc53',
                  court='c9b99b',washi='fff9e2',lacquer='bc2d18',hinoki='f6ad42',
                  pivot='147e79',boss='ba6721',button='ffbf28',dowel='394661',
                  flame='ff4416',cream='ffe59a',rib='c58632',seal='201e30',ink='121123',grip='cd311e')
    path = OUT/'nara_fude.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.24,.53,-1],[0,7,-13],87,None),
             ('interior',[.6,.34,-1],[0,10,0],41,(2,-4)),
             ('section',[.24,.72,-1],[6.2,1,-36],7,(2,-37)),
             ('joinery',[.52,.65,-1],[5.1,1.55,-36.58],2.1,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<17)&(abs(z)<10)&(y<17)&~np.isin(roles,["roller","fascia","kawara","taruki"])
        if i==2:
            return (x>3)&(x<10)&(z<-33)&(y>0)
        if i==3:
            near = np.hypot(x-5.109,z+36.577)<.24
            keep = near&np.isin(roles,['boss','pivot','dowel','button'])
            keep |= (abs(x-5.1)<.86)&(abs(z+36.58)<.57)&np.isin(roles,['hinoki','lacquer'])
            for role,d in [('pivot',.32),('lacquer',.32),('button',.77),('dowel',.45)]:
                mask = keep&(roles==role)
                if role=='button':
                    tri[mask&(y<1.3),:,1] -= .24
                    mask &= y>1.3
                tri[mask,:,1] += d
            return keep
        return y>-1
    compare('nara_fude',tri,rgb,views,filters)


if __name__=='__main__':
    main()
