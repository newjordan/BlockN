"""python -m scripts.hue_sen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hue_sen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(track='814029',shoe='ffa142',pin='18cfb4',eye='d94318',boom='dda959',
                  handle='dda959',pool='21838b',petal='ff799f',robe='ef261a',mask='ffde9c',
                  ink='291810',gold='ffbd2f',lamp='ff4414',pillar='ae2614',reed='dea150',
                  kawara='247361',fascia='c2381b')
    path = OUT/'hue_sen.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'lamp':[.8,.15,.01]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.38,1],[0,13,-10],169,None),
             ('interior',[.47,.29,1],[0,3,4],14,None),
             ('section',[1,0,0],[0,16,0],41,None),
             ('joinery',[.83,.76,1],[0,.58,0],3.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(y<9)&(z<10)&~np.isin(roles,['pillar','taruki','purlin','fascia','kawara'])
        if i==2:
            return (x<.6)&(x>-14)&(abs(z)<16)&~np.isin(roles,['kawara','reed'])
        if i==3:
            keep = np.zeros(len(x),bool)
            for role,delta in [('track',(0,0,0)),('shoe',(0,.34,0)),('pin',(0,1.54,0)),
                               ('eye',(0,.78,0)),('handle',(0,.78,-.28)),('boom',(0,.78,.28))]:
                mask = (roles==role)&(abs(x)<.7)&(abs(z)<8)
                if role in ('boom','handle'):
                    tri[mask,:,2] = np.clip(tri[mask,:,2],-.85,.85)
                tri[mask] += delta
                keep |= mask
            return keep
        return np.ones(len(x),bool)
    compare('hue_sen',tri,rgb,views,filters)


if __name__=='__main__':
    main()
