"""python -m scripts.kanazawa_kasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_kasa import members, lines, COUNT
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='upper':
                groups.append(i)
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Unfold snow stays'
        time = np.linspace(0,12,289)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for j,(start,(p,q,t,r)) in enumerate(zip(groups,lines(),strict=True)):
            phase = .37*(j//COUNT)+.035*(j%COUNT)
            u = np.clip((np.minimum(time,12-time)-phase)/2.5,0,1)
            reach = 6-5.6*np.sin(u*np.pi/2)**2
            bend = np.arccos(np.minimum(1,np.hypot(13,reach)/np.sqrt(205)))
            tilt = np.arctan2(reach,13)-np.arctan2(6,13)
            for k,angle in enumerate((tilt+bend,-2*bend)):
                pivot = q if k else p
                children = [ids[start+1],ids[start+2]] if k else [ids[start]]
                moved.update(children)
                for n in children:
                    mat = nodes[n]['matrix']
                    mat[12:15] = (mat[12:15]-pivot).tolist()
                axis = np.array([-r[2],0,r[0]])
                out = accessor(np.column_stack((np.sin(angle[:,None]/2)*axis,np.cos(angle/2))),'VEC4')
                anim['channels'].append(dict(sampler=2*j+k,target=dict(node=len(nodes),path='rotation')))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                (nodes[-1]['children'] if k else roots).append(len(nodes))
                nodes.append(dict(children=children,translation=(q-p if k else p).tolist()))
        roots[:] = [n for n in roots if n not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='316479',snow='effaff',needle='125449',gold='ffbe46',red='c83316',
                  mast='97592c',fork='ca7844',head='eeaf54',wheel='a22f21',drift='208b86',
                  upper='ffce62',lower='ffce62',knot='e54017',hashira='b63619')
    path = OUT/'kanazawa_kasa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.33,.42,-1],[0,11,0],123,None),
             ('interior',[.62,.5,-1],[0,13,15],41,(2,10)),
             ('section',[.08,.07,-1],[9,9,-25],22,(2,-25)),
             ('joinery',[.68,.47,-1],[9,17.35,-25],4.3,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<19)&(y>=9)&(y<17.98)&(z>1)&(z<29)&(roles!='kawara')
        if i==2:
            return (abs(x-9)<8)&(abs(z+25)<8)&(roles!='lake')
        if i==3:
            keep = (abs(x-9)<2)&(abs(z+25)<2)&np.isin(roles,['fork','head','drift','wheel'])
            for r,d in [('fork',-.32),('head',.24),('wheel',.72)]:
                tri[keep&(roles==r),:,1] += d
            tri[keep&(roles=='drift'),:,0] += 1.05
            return keep
        return y>-2
    compare('kanazawa_kasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
