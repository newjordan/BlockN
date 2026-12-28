"""python -m scripts.taiyuin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_monuments import builder
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    COLORS.update(dragon="059688", yoke="dc3c22", pupil="231338", shoe="ffc659", mast="a32c23",
                  pillar="cc4123", step="c0aba1", bronze="36726a", lintel="341f30", gilt="df9435", paper="ffe3ae")
    path = OUT/'taiyuin.glb'
    if '--reload' not in sys.argv:
        export(path,builder('taiyuin'))
    tri,rgb,roles = reload(path)
    views = [('exterior',[.84,.52,-1],[0,12,53],136,None),
             ('interior',[.11,.37,-1],[0,21,104],12,(2,100)),
             ('section',[-1,0,0],[0,19,54],146,(0,0)),
             ('joinery',[.92,.54,-.62],[9.4,13.6,41.1],4.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<111)&~((z<103)&(roles=="hashira"))&(y<31.5)&(abs(x)<10)&~np.isin(roles,['paper','kumiko','kawara','taruki'])
        if i==3:
            keep = (abs(x-9.4)<1.1)&(abs(z-42)<3)&(abs(y-13)<1.2)&np.isin(roles,['dragon','gold','yoke','shoe','pupil','pillar'])
            tri[roles=='yoke',:,1] += .55
            tri[roles=='shoe',:,1] += .98
            return keep
        return np.ones(len(tri),bool)
    compare('taiyuin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
