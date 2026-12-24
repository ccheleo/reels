# Original character: black-glass robot with pill-shaped LED eyes. build() -> draw(img, closeL, closeR)
import numpy as np, math
from PIL import Image, ImageDraw, ImageFilter, ImageChops
W,H=1080,1920; OY=1340; CH=H-OY; CX=540
L=(0,214,255); R=(96,255,40); EYES=((392,1650),(688,1650))
def build():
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
    q,a=squircle(CX,2010,360,170,2.6); paint(glass(q,2.6,np.array([9,13,22])),a)
    # antennae with light tips
    for sgn,c in ((-1,L),(1,R)):
        x0,y0,x1,y1=CX+sgn*150,1480,CX+sgn*215,1385
        u=np.clip(((xx-x0)*(x1-x0)+(yy-y0)*(y1-y0))/((x1-x0)**2+(y1-y0)**2),0,1)
        paint(np.array([30,40,58]),np.clip(9-np.hypot(xx-x0-u*(x1-x0),yy-y0-u*(y1-y0)),0,1))
        d=np.hypot(xx-x1,yy-y1); paint(np.array(c),np.exp(-(d/34)**2)*.6); paint(np.array(c)*.6+100,np.clip(18-d,0,1))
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
    def eye(k,c):
        col=(L,R)[k]; S=3; w,h=260,240
        m=Image.new('L',(w*S,h*S),0); d=ImageDraw.Draw(m)
        ew,eh=118+22*c,128*(1-c)+13
        d.rounded_rectangle([(w/2-ew/2)*S,(h/2-eh/2)*S,(w/2+ew/2)*S,(h/2+eh/2)*S],int(min(ew,eh)/2*S),fill=255)
        m=m.resize((w,h),Image.LANCZOS)
        im=Image.new('RGBA',(w,h),col+(0,))
        im.putalpha(m.filter(ImageFilter.GaussianBlur(20)).point(lambda v:min(255,int(v*1.15))))
        core=Image.new('RGBA',(w,h),col+(255,)); core.putalpha(m); im.alpha_composite(core)
        hot=Image.new('RGBA',(w,h),(225,255,250,255))
        hm=m.filter(ImageFilter.MinFilter(9 if c>.8 else 25)).filter(ImageFilter.GaussianBlur(9))
        hot.putalpha(hm.point(lambda v:int(v*.75))); im.alpha_composite(hot)
        lines=Image.new('L',(w,h),0); ld=ImageDraw.Draw(lines)
        for y in range(0,h,9): ld.line([0,y,w,y],fill=55,width=2)
        dark=Image.new('RGBA',(w,h),(0,0,0,255)); dark.putalpha(ImageChops.multiply(lines,m)); im.alpha_composite(dark)
        return im
    cache={(k,i):eye(k,i/6) for k in (0,1) for i in range(7)}
    def draw(img,cl=0,cr=0):
        img.paste(base,(0,OY-80),base); t=base.crop((0,CH-1,W,CH)).resize((W,80)); img.paste(t,(0,H-80),t)
        for k,c in ((0,cl),(1,cr)):
            e=cache[k,int(round(max(0,min(1,c))*6))]; ex,ey=EYES[k]
            img.paste(e,(ex-e.width//2,ey-80-e.height//2),e)
    return draw
