"""python -m scripts.andong_byeolsin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.andong_byeolsin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='ae9275',wing='da622e',cap='2fa48e',pine='992f20',tie='23665c',
                  loop='ffbd52',runner='b43724',rib='164940',gold='f4bb52',jade='329785',
                  lip='b3281b',roll='28394b',rafter='ede0af',strut='a33721',purlin='329785',
                  ochre='dc9041',eye='321e1b',nose='bb5a21',seat='ebaf63',riser='906144')
    name = 'andong_byeolsin'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.73,.37,-1],[0,11,0],88,None),
             ('interior',[.73,.23,-1],[0,5,0],23,None),
             ('section',[1,0,0],[0,12,0],40,None),
             ('joinery',[.75,.64,-1],[0,11.7,-12],9,None)]

    def filters(i):
        if i==3:
            tri[r=='cap',:,1] += .33
            level = np.where(r=="cap",np.rint(abs(z+12))-1,np.floor((y-10)/.9+.001))
            tri[:,:,1] += .48*level[:,None]
            return (abs(x)<2)&(z<0)&np.isin(r,['wing','cap'])
        if i==2:
            return (tri[:,:,0].min(1)<1.1)&(tri[:,:,0].max(1)>-1.1)
        if i==1:
            return (y<13.7)&(z>-5)&(x<12)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
