"""python -m scripts.ripoll_seny_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ripoll_seny import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay='bd5939',rust='a44730',ochre='dc7743',yard='987c64',oak='603321',
                  bronze='edb652',clapper='41746e',melt='ffac28',brick='974336',glass='ffcb78',
                  king='d89852',tie='914428',cotter='299594',brace='d78a4a',louvre='b46538',
                  ridge='ffad5d',rafter='cb7544',yoke='bc6136',spine='e09052')
    name = 'ripoll_seny'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'melt':[1,.32,.04]})
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.4,.46,-1],[0,13,0],83,None),
             ('interior',[.46,.28,1],[7,11,23],30,None),
             ('section',[1,0,0],[0,20,0],78,None),
             ('joinery',[1,.45,-.54],[0,12.46,21],4.4,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['tie','king','cotter'])&(abs(x)<1)&(z>6)&((r!='king')|(z<23))
            tri[r=='king',:,1] += 1.55
            tri[r=='cotter',:,1] -= .52
            tri[r=='cotter',:,0] += np.sign(z[r=='cotter']-21)[:,None]*.6
            return mask
        if i==2:
            return (tri[:,:,0].min(1)<.5)&(tri[:,:,0].max(1)>-6)
        if i==1:
            return (z>5)&(x<23)&(x>-16)&np.isin(r,['pad','brace','rafter','king','tie','head','bronze','clapper','rod','hanger','cotter','yoke','spine','brick','melt','louvre','belt'])&(np.hypot(x,z)<32)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
