"""python -m scripts.kiso_seki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_seki import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        moving = False
        for i,(role,m) in enumerate(members()):
            if role=='socket':
                moving = False
            if role=='drum' or role=='log' and groups[-1][0] is not None:
                groups.append((m.bounds.mean(0)*[1,0,1] if role=='drum' else None,[]))
                moving = True
            if moving:
                groups[-1][1].append(i)
            yield role,m
    export(path,stream,emission={'paper':[1,.39,.07]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,32,257)
        travel = 72*(1-np.cos(t*np.pi/16))
        clock = accessor(t[:,None],'SCALAR')
        moved = set()
        for pivot,group in groups:
            children = [ids[i] for i in group]
            moved.update(children)
            parent = dict(children=children)
            if pivot is None:
                target = 'translation'
                out = accessor(np.column_stack([0*t,0*t,travel]),'VEC3')
                parent['name'] = 'Raft'
            else:
                x,_,z = pivot
                for j in children:
                    mat = nodes[j]['matrix']
                    mat[12:15] = (mat[12:15]-pivot).tolist()
                parent.update(translation=pivot.tolist(),name=f'Gate {x:g}/{z:g}')
                d = travel-72-z
                a = np.sign(x)*np.pi/4*np.clip(np.minimum(d+19,29-d)/10,0,1)
                target = 'rotation'
                out = accessor(np.column_stack([0*t,np.sin(a),0*t,np.cos(a)]),'VEC4')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            doc['scenes'][0]['nodes'].append(len(nodes))
            nodes.append(parent)
        roots = doc['scenes'][0]['nodes']
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='167582',paper='ffbd43',cliff='58616b',red='cf3224',gold='ffbf34',
                  drum='ba5527',pin='ffe055',lever='338b8b',cross='b7241c',boom='df9444',
                  log='b97943',deck='bc804c',kawara='304461',pile='613728',hashira='b92f21')
    path = OUT/'kiso_seki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.76,.8,-1],[0,12,0],159,None),
             ('interior',[-.63,.55,-1],[20,15,-42],28,None),
             ('section',[.02,.03,-1],[12,15,-42],39,None),
             ('joinery',[-.75,.86,-1],[-11,1.6,-42],8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            floor = (roles=="deck")&(y<7)&(x>12)&(tri[:,:,2].min(1)<-50)
            tri[floor,:,2] = np.clip(tri[floor,:,2],-49,-34)
            return (x>12)&(x<27)&(((z>-47)&(z<-34))|floor)&(y<21)&(y>6)
        if i==2:
            return (x>0)&(z>-42.5)&(z<-35)&~np.isin(roles,['water','cliff'])
        if i==3:
            keep = (x<0)&(z<-30)&np.isin(roles,['drum','pin','boom','lever','cross'])
            for r,shift in [('boom',[2.6,0,0]),('lever',[3,0,0]),('cross',[0,0,-3]),('pin',[0,0,-2])]:
                tri[roles==r] += shift
            return keep
        return np.ones(len(x),bool)
    compare('kiso_seki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
