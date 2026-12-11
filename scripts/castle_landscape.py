"""Seeded scenery for the castle film. World coordinates in metres, Y up."""
import numpy as np
import trimesh


def landscape(width,depth,summit,region):
    rng=np.random.default_rng(421+region)
    def ground(x,z):
        r=np.sqrt((x/(width*.55))**2+(z/(depth*.56))**2)
        d=np.hypot(x,z)
        valley= -17 + 9*np.sin(x*.028+z*.014)+5*np.sin(z*.06-x*.017)+2*np.cos(x*.09+z*.055)
        saddle=1-np.exp(-np.maximum(r-.50,0)**2*2.4)
        near=(summit-.5-3*np.maximum(r-.6,0))* (1-saddle)+valley*saddle
        hills=np.clip((d-100)/170,0,1)
        mountain=(105,55,79)[region]*(.38+.32*np.cos(x*.009-z*.013)+.22*np.cos(z*.023+x*.004)+.105*np.sin(x*.06+z*.038))
        if region==0:
            # From the Marienbrücke side, the palace is seen against the foothills
            # and plains to the north, not against a second wall of Alpine peaks.
            mountain*=.20+.80*np.clip((z+50)/145,0,1)
        return near + hills*mountain
    # Near-field irregular triangles, cheaper mesh further out.
    axis=np.r_[-np.arange(620,120,-8),np.arange(-120,120,2.5),np.arange(120,621,8)]
    x,z=np.meshgrid(axis,axis);x+=rng.uniform(-.85,.85,x.shape);z+=rng.uniform(-.85,.85,z.shape)
    v=np.stack([x,ground(x,z),z],-1);tri=np.vstack([np.stack([v[:-1,:-1],v[1:,:-1],v[1:,1:]],2).reshape(-1,3,3),np.stack([v[:-1,:-1],v[1:,1:],v[:-1,1:]],2).reshape(-1,3,3)])
    avg=tri.mean(axis=1); moor=np.sin(avg[:,0]*.11)+np.sin(avg[:,2]*.09); col=np.array([.26,.335,.19])+moor[:,None]*[.019,.015,.004];
    if region==0:
        snow=np.clip((avg[:,1]-46)/17,0,1)[:,None];col=col*(1-snow)+np.array([.81,.825,.81])*snow
    def paint(t,c):return np.concatenate([t,np.broadcast_to(c[:,None,:],t.shape)],2).astype('f4').reshape(-1,6)
    result=[paint(tri,col)]
    for near,count in ((True,950),(False,4500)):
        radius=rng.uniform(.88,3.0,count) if near else rng.uniform(2.5,12,count)
        theta=rng.uniform(0,np.pi*2,count); tx=radius*np.cos(theta)*width*.58;tz=radius*np.sin(theta)*depth*.58
        clear=(radius>1.04)&((tx<width*.22)|(np.abs(tz+depth*.16)>2.2))
        tx,tz=tx[clear],tz[clear];ty=ground(tx,tz)-.10;count=len(tx)
        ht=rng.uniform(3.,9.,count)*(1.0 if near else 1.35); rr=ht*rng.uniform(.145,.24,count)
        phase=rng.uniform(0,6.28,count); tint=rng.uniform(.8,1.18,count); spruce=rng.uniform(0,1,count)
        # Each branch tier has an irregular toothed rim; vary lean and crown between trees.
        for level in range(5 if near else 3):
            tiers=5 if near else 3; frac=level/tiers; y=.05+.77*frac; radial=rr*(1-.85*frac); sides=12 if near else 7
            a=np.arange(sides)*2*np.pi/sides+phase[:,None]+level*.68
            rad=radial[:,None]*rng.uniform(.72,1.10,(count,sides)); lip=rng.uniform(-.07,.04,(count,sides))
            bot=np.stack([tx[:,None]+rad*np.cos(a),ty[:,None]+(y+lip)*ht[:,None],tz[:,None]+rad*np.sin(a)],2)
            top=np.stack([tx+.10*rr*frac,ty+np.minimum(1,y+.48)*ht,tz],1)
            t=np.stack([bot,np.roll(bot,-1,1),np.broadcast_to(top[:,None,:],bot.shape)],2).reshape(-1,3,3)
            c=np.stack([.10+.09*spruce,.20+.085*spruce,.16-.018*spruce],1)*tint[:,None]*(1+.17*frac)
            result.append(paint(t,np.repeat(c,sides,0)))
    # Deciduous woodland dominates the Moselle valley and the Swabian Alb. Use
    # compound crowns, not scaled firs: overlapping lobes catch the raking light.
    canopy=trimesh.creation.icosphere(subdivisions=1); unit=np.asarray(canopy.vertices); faces=canopy.faces
    n=(390,1350,1150)[region]; a=rng.uniform(0,2*np.pi,n);rad=rng.uniform(.82,5.8,n)
    x=np.cos(a)*rad*width*.60; z=np.sin(a)*rad*depth*.6
    road=(.235,-.22,-.027)[region]*width; keep=(rad>1.)&((z>0)|(np.abs(x-road)>4.0))
    x,z=x[keep],z[keep]; n=len(x); h=rng.uniform(2.5,7.5,n); y=ground(x,z); tint=rng.random(n)
    base=np.stack([.16+.24*tint,.28+.12*tint,.175-.06*tint],1)
    for j in range(4):
        a=rng.uniform(0,6.28,n); v=unit[None,:,:]*rng.uniform(.85,1.13,(n,len(unit),1))*h[:,None,None]*np.array([.34,.39,.34])
        v+=np.stack([x+np.cos(a)*h*.21,y+h*(.67 if j==3 else .47),z+np.sin(a)*h*.21],1)[:,None,:]
        t=v[:,faces].reshape(-1,3,3);c=np.repeat(base*rng.uniform(.89,1.07,(n,1)),len(faces),0)
        result.append(paint(t,c))
    return np.vstack(result)
