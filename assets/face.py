# Reusable stylised face. build() -> draw(img, closeL, closeR)  (screen coords, 1080x1920)
import numpy as np, math, random
from PIL import Image, ImageDraw, ImageFilter
W,H=1080,1920; OY=880; CH=H-OY; CX=540
EYES=((428,1392),(652,1392))
def bez(p,n=40):
    t=np.linspace(0,1,n)[:,None]; p=[np.array(q,float) for q in p]
    while len(p)>1: p=[a+(b-a)*t for a,b in zip(p[:-1],p[1:])]
    return [tuple(v) for v in p[0]]
def path(*segs): return [q for s in segs for q in bez(s)]
def mask(poly,blur=0,S=3):
    m=Image.new('L',(W*S,CH*S),0); ImageDraw.Draw(m).polygon([(x*S,(y-OY)*S) for x,y in poly],fill=255)
    m=m.resize((W,CH),Image.LANCZOS)
    if blur: m=m.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(m).astype(np.float32)/255
def mirror(pts): return [(2*CX-x,y) for x,y in pts]
def build():
    yy,xx=np.mgrid[OY:H,0:W].astype(np.float32)
    def g(x,y,sx,sy): return np.exp(-(((xx-x)/sx)**2+((yy-y)/sy)**2))
    out=np.zeros((CH,W,4),np.float32)
    def paint(col,a):
        a=np.clip(a,0,1)[...,None]; oa=out[...,3:]
        na=a+oa*(1-a); out[...,:3]=(np.clip(col,0,255)*a+out[...,:3]*oa*(1-a))/np.maximum(na,1e-6); out[...,3:]=na
    hairc=np.array([14,17,30],np.float32)
    # back hair
    half=path([(540,1020),(330,1020),(228,1150),(232,1360)],[(232,1360),(236,1560),(170,1700),(190,1920)])
    back=half+mirror(half)[::-1]
    bm=mask(back)
    paint(hairc+g(300,1250,90,330)[...,None]*np.array([0,95,110])+g(780,1250,90,330)[...,None]*np.array([50,130,20]),bm)
    # shoulders and neck
    sh=path([(455,1700),(440,1800),(360,1830),(190,1870)],[(190,1870),(150,1885),(130,1900),(120,1920)])
    sh=sh+[(120,1920),(960,1920)]+mirror(sh)[::-1]
    paint(np.array([12,22,34])+g(250,1900,150,70)[...,None]*np.array([0,130,140])+g(830,1900,150,70)[...,None]*np.array([60,150,30]),mask(sh))
    skin=np.array([232,184,164],np.float32)
    neck=[(450,1640),(630,1640),(636,1790),(672,1850),(540,1900),(408,1850),(444,1790)]
    nm=mask(neck,3)
    ns=(.78-.42*g(540,1760,200,60))[...,None]*skin*(1-((xx-CX)/190)**2*.45)[...,None]
    paint(ns,nm)
    # face
    half=path([(540,1085),(380,1085),(285,1195),(283,1365)],[(283,1365),(281,1500),(320,1600),(400,1690)],[(400,1690),(455,1750),(500,1778),(540,1778)])
    face=half+mirror(half)[::-1]; fm=mask(face)
    def blur(a,sg):   # float blur: no contour banding on the skin
        n=(a.shape[0]+4*int(sg),a.shape[1]+4*int(sg))
        fy=np.fft.fftfreq(n[0])[:,None]; fx=np.fft.rfftfreq(n[1])[None,:]
        return np.fft.irfft2(np.fft.rfft2(a,n)*np.exp(-2*(math.pi*sg)**2*(fx*fx+fy*fy)),n)[:a.shape[0],:a.shape[1]]
    z=blur(fm,55).astype(np.float32)
    z=np.clip(z-.35,0,1)**.6*190
    z+=26*g(540,1455,24,95)+30*g(540,1512,36,30)+10*g(508,1520,20,18)+10*g(572,1520,20,18)
    z+=13*g(428,1328,85,30)+13*g(652,1328,85,30)-17*g(428,1394,75,42)-17*g(652,1394,75,42)
    z+=12*g(385,1505,75,60)+12*g(695,1505,75,60)+11*g(540,1597,55,16)+12*g(540,1635,50,17)-7*g(540,1615,60,6)+15*g(540,1722,62,38)-6*g(540,1667,55,16)
    gy,gx=np.gradient(z); nz=1/np.sqrt(gx**2+gy**2+1); nx,ny=-gx*nz,-gy*nz
    lam=np.clip(nx*-.18+ny*-.45+nz*.87,0,1)
    col=skin*(.34+.72*lam)[...,None]
    side=np.clip((np.abs(xx-CX)-120)/165,0,1)
    col=col*(1-.30*side[...,None])
    col+=(np.clip(-nx,0,1)**1.6*side)[...,None]*np.array([-40,150,170])+(np.clip(nx,0,1)**1.6*side)[...,None]*np.array([40,170,-20])
    col+=(np.clip(nx*-.12+ny*-.42+nz*.90,0,1)**34)[...,None]*np.array([60,55,52])
    # blush, shadows, nose
    col+=(g(385,1505,62,40)+g(695,1505,62,40))[...,None]*np.array([22,-14,-6])
    for ex,ey in EYES: col*=(1-.20*g(ex,ey-22,78,26))[...,None]
    col*=(1-.38*g(515,1532,11,6)-.38*g(565,1532,11,6)-.14*g(540,1548,46,10))[...,None]
    paint(col,fm)
    # lips
    up=path([(470,1615),(500,1600),(518,1581),(540,1592)],[(540,1592),(562,1581),(580,1600),(610,1615)],[(610,1615),(575,1617),(505,1617),(470,1615)])
    lo=path([(470,1615),(505,1618),(575,1618),(610,1615)],[(610,1615),(585,1652),(562,1662),(540,1662)],[(540,1662),(518,1662),(495,1652),(470,1615)])
    paint(np.array([170,74,94])+(lam-.7)[...,None]*120,mask(up,1)*.95)
    paint(np.array([204,100,116])+(lam-.7)[...,None]*140+g(540,1636,34,9)[...,None]*np.array([60,60,60]),mask(lo,1)*.95)
    paint(np.array([95,34,52]),mask(path([(470,1615),(505,1611),(525,1620),(540,1617)],[(540,1617),(555,1620),(575,1611),(610,1615)],[(610,1615),(575,1622),(505,1622),(470,1615)]),1))
    # brows
    brow=path([(352,1338),(385,1298),(450,1296),(500,1320)],[(500,1320),(496,1330),(494,1332),(492,1334)],[(492,1334),(445,1314),(395,1316),(352,1338)])
    for b in (brow,mirror(brow)): paint(np.array([52,34,40]),mask(b,1.5)*.93)
    # front hair: parted fringe and side locks
    l=path([(548,1010),(380,1000),(250,1110),(256,1320)],[(256,1320),(262,1460),(232,1600),(250,1760)],
           [(250,1760),(300,1640),(282,1500),(296,1380)],[(296,1380),(305,1210),(420,1190),(548,1086)])
    r=path([(532,1010),(700,1000),(830,1110),(824,1320)],[(824,1320),(818,1460),(848,1600),(830,1760)],
           [(830,1760),(780,1640),(798,1500),(784,1380)],[(784,1380),(775,1230),(600,1205),(532,1086)])
    top=path([(330,1110),(400,990),(680,990),(750,1110)],[(750,1110),(640,1075),(440,1075),(330,1110)])
    hm=np.maximum(np.maximum(mask(l),mask(r)),mask(top))
    sm=Image.new('L',(W*2,CH*2),0); d=ImageDraw.Draw(sm); rnd=random.Random(5)
    for i in range(520):
        s=rnd.choice((-1,1)); a=rnd.random()
        p=[(540+s*rnd.uniform(0,40),1010+a*75),(540+s*(120+a*200),1010+a*120),(540+s*(250+rnd.uniform(-25,45)),1180+a*160),(540+s*(270+rnd.uniform(-50,60)),1380+a*420)]
        d.line([(x*2,(y-OY)*2) for x,y in bez(p)],fill=rnd.randint(30,255),width=rnd.randint(1,3),joint='curve')
    st=np.asarray(sm.resize((W,CH),Image.LANCZOS)).astype(np.float32)/255
    shade=np.asarray(Image.fromarray((hm*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14))).astype(np.float32)/255
    paint(np.array([8,8,14]),np.clip(shade*1.3,0,1)*fm*(1-hm)*.38)   # soft shadow on skin
    tint=g(280,1250,200,420)[...,None]*np.array([0,150,170])+g(800,1250,200,420)[...,None]*np.array([80,190,30])+g(540,1060,190,70)[...,None]*np.array([70,80,110])
    paint(hairc+tint*(.18+1.1*st)[...,None]+st[...,None]*np.array([18,22,36]),hm)
    base=Image.fromarray(np.dstack([out[...,:3],out[...,3]*255]).clip(0,255).astype(np.uint8),'RGBA')
    lid=base.copy()
    def eye(k,c):
        ex,ey=EYES[k]; S=4; bw,bh=200,130; ox,oy=ex-100,ey-70
        P=lambda pts:[((x-ox)*S,(y-oy)*S) for x,y in pts]
        sgn=-1 if k==0 else 1; inner=(ex-sgn*64,ey+6); outer=(ex+sgn*68,ey-6)
        lower=bez([inner,(ex-sgn*26,ey+30),(ex+sgn*30,ey+30),outer])
        openU=bez([inner,(ex-sgn*36,ey-40),(ex+sgn*30,ey-46),outer])
        shutU=bez([inner,(ex-sgn*26,ey+24),(ex+sgn*30,ey+24),outer])
        upper=[(a[0]+(b[0]-a[0])*c,a[1]+(b[1]-a[1])*c) for a,b in zip(openU,shutU)]
        im=Image.new('RGBA',(bw*S,bh*S))
        hole=Image.new('L',im.size,0); ImageDraw.Draw(hole).polygon(P(upper+lower[::-1]),fill=255)
        ball=Image.new('RGBA',im.size,(236,240,244,255)); d=ImageDraw.Draw(ball)
        ix,iy=ex,ey-1
        iris=(0,196,214) if k==0 else (74,205,48)
        for rad,colr in ((31,(10,34,40)),(28,tuple(int(v*.6) for v in iris)),(23,iris),(15,tuple(min(255,int(v*.6+90)) for v in iris)),(12,(5,8,12))):
            d.ellipse(P([(ix-rad,iy-rad),(ix+rad,iy+rad)]),fill=colr+(255,))
        for hx,hy,r_ in ((-9,-10,7),(9,9,3)): d.ellipse(P([(ix+hx-r_,iy+hy-r_),(ix+hx+r_,iy+hy+r_)]),fill=(255,255,255,255))
        sh=Image.new('RGBA',im.size); ImageDraw.Draw(sh).line(P(upper),fill=(40,20,40,150),width=14*S)
        ball.alpha_composite(sh.filter(ImageFilter.GaussianBlur(5*S)))
        im.paste(ball,(0,0),hole)
        d=ImageDraw.Draw(im)
        d.line(P(lower),fill=(132,76,78,200),width=2*S,joint='curve')
        d.line(P([(x,y-13-9*(1-c)) for x,y in openU[5:-4]]) if c<.5 else P([(x,y-20) for x,y in openU[6:-5]]),fill=(150,92,92,120),width=3*S,joint='curve')
        d.line(P(upper),fill=(28,14,24,255),width=int(6.5*S),joint='curve')
        for i in range(8,40,3):   # lashes
            x,y=upper[i]; f=(i-8)/31
            dx=sgn*(3+17*f); dy=(-1 if c<.55 else 1)*(9+9*math.sin(math.pi*min(1,f*.85+.1)))
            d.line(P(bez([(x,y),(x+dx*.35,y+dy*.8),(x+dx,y+dy)],10)),fill=(28,14,24,255),width=int(2.6*S),joint='curve')
        return im.resize((bw,bh),Image.LANCZOS),(ox,oy)
    cache={(k,i):eye(k,i/6) for k in (0,1) for i in range(7)}
    def draw(img,cl=0,cr=0):
        img.paste(base,(0,OY),base)
        for k,c in ((0,cl),(1,cr)):
            e,pos=cache[k,int(round(max(0,min(1,c))*6))]; img.paste(e,pos,e)
    return draw
