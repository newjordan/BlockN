"""python -m scripts.akita_kanto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akita_kanto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shell="148986",lid="ce4021",binding="ffbb21",tip="d49137",root="99432b",
                  paper="ffdf91",red="e43920",hashira="be3222",masu="148986",hijiki="dd842c")
    path = OUT/'akita_kanto.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.49,1],[0,16,0],178,None),
             ('interior',[.7,.26,1],[10,8,0],21,None),
             ('section',[.08,.035,1],[0,19,0],43,None),
             ('joinery',[.74,.45,1],[0,16.95,0],3.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i in (1,2):
            a,b = (-7,5) if i==1 else (-2,2)
            within = (tri[:,:,2].min(1)<b)&(tri[:,:,2].max(1)>a)
            tri[:,:,2] = np.clip(tri[:,:,2],a,b)
            gallery = (tri[:,:,0].min(1)>5)&(tri[:,:,0].max(1)<15)&(tri[:,:,1].max(1)<18)
            if i==1:
                return within&gallery&~((roles=="board")&(y>1))&~np.isin(roles,['kawara','fascia'])&~(
                    (y<8.1)&np.isin(roles,['knee','post','beam','board','ishi'])&((abs(x-10)>2.7)|(roles=="knee")))
            central = (np.abs(tri[:,:,0]).max(1)<=8.01)
            wings = (np.abs(tri[:,:,0]).max(1)<15)&(y<18)&(y>8.1)
            bases = (np.abs(tri[:,:,0]).max(1)<13)&np.isin(roles,['hashira','ishi','board'])&((y<1)|(roles=="hashira"))
            return within&(central|wings|bases)
        if i==3:
            keep = (abs(x)<1)&(abs(z)<1)&np.isin(roles,['tip','root','shell','lid','binding'])
            tri[keep&(roles=='shell')] -= [0,0,1.05]
            tri[keep&(roles=='lid')] += [0,0,1.05]
            tri[keep&(roles=='binding')&(y>17)] += [0,.43,0]
            tri[keep&(roles=='binding')&(y<17)] -= [0,.43,0]
            return keep
        return np.ones(len(x),bool)
    compare('akita_kanto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
