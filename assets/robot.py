# Original character: black-glass robot with pill-shaped LED eyes. build() -> draw(img, closeL, closeR)
import numpy as np, math
from PIL import Image, ImageDraw, ImageFilter, ImageChops
W,H=1080,1920; OY=1340; CH=H-OY; CX=540
L=(0,214,255); R=(96,255,40); EYES=((392,1625),(688,1625))
def build(body=True):
    yy,xx=np.mgrid[OY:H,0:W].astype(np.float32)
    out=np.zeros((CH,W,4),np.float32)
    def paint(col,a):
        a=np.clip(a,0,1)[...,None]; oa=out[...,3:]; na=a+oa*(1-a)
        out[...,:3]=(np.clip(col,0,255)*a+out[...,:3]*oa*(1-a))/np.maximum(na,1e-6); out[...,3:]=na
    def squircle(cx,cy,a,b,n):
        q=(np.abs((xx-cx)/a)**n+np.abs((yy-cy)/b)**n)
        return q, np.clip((1-q**(1/n))*min(a,b)+.5,0,1)
    side=lambda: np.clip((xx-CX)/300,-1,1)
    def glass(q,n,base,power=1.0):
        r=np.clip(q**(1/n),0,1); s=side()
        col=np.zeros((CH,W,3),np.float32)+base
        rim=(r**6)[...,None]*power
        col+=rim*np.where((s<0)[...,None],np.array(L),np.array(R))*np.clip(np.abs(s)*1.5,0,1)[...,None]*.85
        return col
    # collar / shoulders
    q,a=squircle(CX,2010,360,170,2.6)
    if body: paint(glass(q,2.6,np.array([9,13,22])),a)
    # side discs
    for sgn,c in ((-1,L),(1,R)):
        d=np.hypot((xx-(CX+sgn*318))/.75,yy-1660); paint(np.array([14,20,32]),np.clip(78-d,0,1))
        paint(np.array(c),np.clip(5-np.abs(d-52),0,1)*.9)
    # head
    q,a=squircle(CX,1665,315,225,3.2); col=glass(q,3.2,np.array([7,10,18]),1.1)
    col+=np.clip(1-(yy-1440)/230,0,1)[...,None]*np.array([14,26,40])
    col+=(np.exp(-(((xx-400)/150)**2+((yy-1490)/34)**2))*.8)[...,None]*np.array([120,170,190])
    paint(col,a)
    # visor
    q,a=squircle(CX,1655,262,135,3.6); paint(glass(q,3.6,np.array([2,3,7]),.35),a)
    paint(np.array([150,190,210]),np.clip(3-np.abs(q**(1/3.6)-1)*135,0,1)*.28)
    paint(np.array([200,230,240]),np.exp(-((((xx-CX)+(yy-1655)*1.6+150)/20)**2))*a*.10)
    base=Image.fromarray(np.dstack([out[...,:3],out[...,3]*255]).clip(0,255).astype(np.uint8),'RGBA')
    def eye(k,c,fast=False):
        col=(L,R)[k]; S=3; w,h=260,240
        m=Image.new('L',(w*S,h*S),0); d=ImageDraw.Draw(m)
        if c<.7:
            ew,eh=118+14*c,128*(1-c)+22
            d.rounded_rectangle([(w/2-ew/2)*S,(h/2-eh/2)*S,(w/2+ew/2)*S,(h/2+eh/2)*S],int(min(ew,eh)/2*S),fill=255)
            if fast:
                sg=1 if k==0 else -1; top=h/2-eh/2
                d.polygon([((w/2-sg*90)*S,(top-40)*S),((w/2+sg*90)*S,(top-40)*S),((w/2+sg*90)*S,(top+eh*.34)*S),((w/2-sg*90)*S,(top-4)*S)],fill=0)
        else:   # happy closed eye
            pts=[((w/2+62*u)*S,(h/2-22+44*u*u)*S) for u in np.linspace(-1,1,40)]
            d.line(pts,fill=255,width=20*S,joint='curve')
            for x,y in (pts[0],pts[-1]): d.ellipse([x-10*S,y-10*S,x+10*S,y+10*S],fill=255)
        m=m.resize((w,h),Image.LANCZOS)
        im=Image.new('RGBA',(w,h),col+(0,))
        im.putalpha(m.filter(ImageFilter.GaussianBlur(18)).point(lambda v:min(255,int(v*1.2))))
        core=Image.new('RGBA',(w,h),col+(255,)); core.putalpha(m); im.alpha_composite(core)
        hot=Image.new('RGBA',(w,h),(225,255,250,255))
        hm=m.filter(ImageFilter.MinFilter(9 if c>=.7 else 25)).filter(ImageFilter.GaussianBlur(6 if c>=.7 else 9))
        hot.putalpha(hm.point(lambda v:int(v*.75))); im.alpha_composite(hot)
        lines=Image.new('L',(w,h),0); ld=ImageDraw.Draw(lines)
        for y in range(0,h,9): ld.line([0,y,w,y],fill=55,width=2)
        dark=Image.new('RGBA',(w,h),(0,0,0,255)); dark.putalpha(ImageChops.multiply(lines,m)); im.alpha_composite(dark)
        return im
    cache={(k,i,f):eye(k,i/6,f) for k in (0,1) for i in range(7) for f in (False,True)}
    # reflections of the checker floor and balls, curved over the glass head
    _,hm=squircle(CX,1665,315,225,3.2)
    u=(xx-CX)/315; v=(yy-1665)/225; z=np.sqrt(np.clip(1-u*u*.8-v*v*.8,.05,1)); U=u/(z+.45); V=v/(z+.45)
    refl=[]
    for p in range(24):
        ph=p/24*2
        chk=((np.floor(U*6)+np.floor(V*7+ph+U*U*4))%2)
        al=chk*np.clip((v+.15)*1.3,0,1)*.17
        col=np.where((u<0)[...,None],np.array(L),np.array(R)).astype(np.float32)
        for bx,by,br in ((-.62,-.55,.075),(.66,-.48,.055),(.5,-.66,.032),(-.45,-.72,.028)):
            q=((u-bx-.02*math.sin(p/24*2*math.pi))/br)**2+((v-by)/(br*1.35))**2
            spot=np.clip((1-q)*3,0,1)
            al=np.maximum(al,spot*.5); col=np.where(spot[...,None]>0,col*.4+np.clip(1-q,0,1)[...,None]*190,col)
        refl.append(Image.fromarray(np.dstack([col.clip(0,255),al*hm*255]).astype(np.uint8),'RGBA'))
    def draw(img,cl=0,cr=0,t=0,age=9,level=0,fast=False,beat=.625,face=True):
        lay=base.copy(); lay.alpha_composite(refl[int(t*12)%24])
        for k,c in (((0,cl),(1,cr)) if face else ()):
            e=cache[k,int(round(max(0,min(1,c))*6)),fast]; ex,ey=EYES[k]
            lay.alpha_composite(e,(ex-e.width//2,ey-OY-e.height//2))
        d=ImageDraw.Draw(lay)
        for i in (range(9) if face else ()):   # equaliser mouth
            f=1-abs(i-4)/6
            hgt=7+46*level*f*(.65+.35*math.sin(t*19+i*1.9))
            x=CX+(i-4)*24; y=1738-OY; col=tuple(int(a_+(b_-a_)*i/8) for a_,b_ in zip(L,R))
            d.rounded_rectangle([x-7,y-hgt/2,x+7,y+hgt/2],7,fill=col+(60,))
            d.rounded_rectangle([x-5,y-hgt/2+2,x+5,y+hgt/2-2],5,fill=col+(255,))
        bob=int(round(8*math.sin(math.pi*((t/beat)%1)))) if face else 0
        sq=math.sin(min(1,age/.22)*math.pi)*(1 if age<.22 else 0)
        ww,hh=int(W*(1+.035*sq)),int(CH*(1-.05*sq))
        top=OY-80-bob+(CH-hh)
        # antennae: spring wobble after each hit
        wob=math.exp(-age*7)*math.sin(age*38)*28 if age<1 else 0
        d0=ImageDraw.Draw(img,'RGBA')
        for sgn,c_ in ((-1,L),(1,R)):
            x0,y0=CX+sgn*150*ww/W,1400+(CH-hh)*.6-bob; x1,y1=CX+sgn*215+wob*sgn,1305-bob+abs(wob)*.4+(CH-hh)
            d0.line([x0,y0,(x0+x1)/2-wob*sgn*.4,(y0+y1)/2,x1,y1],fill=(52,68,94,255),width=15,joint='curve')
            for rad,al in ((38,35),(28,70),(19,255)): d0.ellipse([x1-rad,y1-rad,x1+rad,y1+rad],fill=c_+(al,))
            d0.ellipse([x1-9,y1-11,x1+3,y1+1],fill=(235,255,250,230))
        big=lay.resize((ww,hh),Image.BICUBIC) if sq else lay
        if img.mode=='RGBA': img.alpha_composite(big,(max(0,(W-ww)//2),int(top)),(max(0,(ww-W)//2),0))
        else: img.paste(big,((W-ww)//2,int(top)),big)
        if not body: return
        tail=big.crop((0,hh-1,ww,hh)).resize((ww,max(1,H-int(top)-hh)))
        img.paste(tail,((W-ww)//2,int(top)+hh),tail)
    return draw
