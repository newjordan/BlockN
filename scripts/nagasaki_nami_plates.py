"""python -m scripts.nagasaki_nami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_nami import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    COLORS.update(cheekpin='e68532',bone='ffcf74',pole='ac3921',button='ffbe21',axle='262343',
                  flame='ff4021',jade='00b381',sea='075680',ivory='fffbea',ink='191532',runner='b53a17',deck='99674a')
    export_rig(path,fixed,groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'nagasaki_nami.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.56,-1],[0,4,-7],118,None),
             ('interior',[-.43,.28,-1],[0,9,-3],23,(2,-2)),
             ('section',[.1,.09,-1],[37,-2,-25],17,(2,-25.04)),
             ('joinery',[.57,.41,-1],[.28,1,-25],3.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z<10)&(z>-11)&(y<17)&(abs(x)<10)&~np.isin(roles,['board','baluster','rail'])
        if i==2:
            return (x>26)&(z>-28)&(z<-21.5)
        if i==3:
            keep = (abs(x)<3.6)&(abs(z+25)<.6)&np.isin(roles,['cheekpin','bone','pole','button','axle'])
            for role,d in [('cheekpin',.38),('button',.76),('bone',.09)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+25)
            return keep
        return np.ones(len(x),bool)
    compare('nagasaki_nami',tri,rgb,views,filters)


if __name__=='__main__':
    main()
