import sys, math, wave, subprocess, os
import robot as face
src=open('v9.py').read().replace("BPM=100;","BPM=96;")
a=src.index("SC=["); b=src.index("starts=[sum")
src=src[:a]+"SC=[(8,[],[],'','','')]\n"+src[b:]
pre=src.split("def frame(t):")[0].split("HW,HH=560,820")
# keep the world and helpers, skip the slow hand rendering
rest=pre[1][pre[1].index("# calm moving world"):] if "# calm moving world" in pre[1] else pre[1][pre[1].index("def cyc("):]
exec(pre[0]+rest)
audio=src[src.index("SR=44100; N="):src.index("p=subprocess.Popen")].replace("'a9.wav'","'shoulder.wav'")
assert abs(TOTAL-20)<1e-9
NOTE={'r':neon(R),'l':neon(L)}
B=.625
NOTES={'r':[1,3,5,7, 9,11,13,15, 17,18,21,23, 24,25,26,27.5,29,30,31],
       'l':[2,4,6, 10,12,14, 19,20,21,23, 24.5,25.5,27,28,29,30.5,31]}
hits={k:[b*B for b in v] for k,v in NOTES.items()}
VH={k:[h+o for o in (-TOTAL,0,TOTAL) for h in v] for k,v in hits.items()}
head=face.build(body=False)
def pad(col,a_,b_,n=2.8):
    w,h=2*a_+4,2*b_+4; y,x=np.mgrid[0:h,0:w].astype(np.float32); u=(x-w/2)/a_; v=(y-h/2)/b_
    q=np.abs(u)**n+np.abs(v)**n; rr=np.clip(q**(1/n),0,1); al=np.clip((1-q**(1/n))*min(a_,b_)+.5,0,1)
    c=np.zeros((h,w,3))+np.array([9,15,26]); c+=(rr**4)[...,None]*np.array(col)*.9
    c+=np.clip(-v,0,1)[...,None]**2*np.array(col)*.35
    c+=np.exp(-(((u+.25)/.5)**2+((v+.6)/.12)**2))[...,None]*np.array([150,190,200])*.7
    return Image.fromarray(np.dstack([c.clip(0,255),al*255]).astype(np.uint8),'RGBA')
PAD={'r':pad(R,165,112),'l':pad(L,165,112)}; TORSO=pad((40,110,120),215,230,3.4)
def lift(k,t):
    v=0
    for h in VH[k]:
        d=t-h
        if -.13<d<=0: v=max(v,math.sin((1+d/.13)*math.pi/2))
        elif 0<d<=.05: v=1
        elif .05<d<.24: v=max(v,.5+.5*math.cos(math.pi*(d-.05)/.19))
    return v
def cute(lay,t):
    S=2; ox,oy=270,1430; w,h=540,340
    im=Image.new('RGBA',(w*S,h*S)); d=ImageDraw.Draw(im)
    def P(x,y,rx,ry): return [(x-ox-rx)*S,(y-oy-ry)*S,(x-ox+rx)*S,(y-oy+ry)*S]
    # pupils glance toward whichever ball lands next
    num=den=0.0
    for k,sx in (('r',1),('l',-1)):
        for h_ in VH[k]:
            dt=h_-t
            if -.3<dt<.9:
                wgt=math.exp(-((dt-.2)/.22)**2); num+=sx*wgt; den+=wgt
    look=num/(den+.25)
    mood=next((m for a_,b_,m in ((4.4,5.0,'curious'),(7.5,8.4,'side'),(10.6,11.8,'cross'),(13.1,14.3,'stars'),
          (15.0,15.9,'wow'),(17.5,18.8,'dizzy'),(19.1,19.7,'joy')) if a_<=t<b_),'normal')
    for k,ex in ((0,392),(1,688)):
        col=(L,R)[k]; ey=1545; rx=ry=66; px=look*24; py=-6; pr=34; sx=1 if k==0 else -1
        if mood=='joy':
            pts=[((ex-ox+62*u)*S,(ey-oy-18+42*u*u)*S) for u in np.linspace(-1,1,30)]
            d.line(pts,fill=col+(255,),width=22*S,joint='curve'); continue
        if mood=='curious': ry=rx=78 if k==1 else 50; pr=38 if k==1 else 24; py=-18
        if mood=='side': ry=44; px=34*math.sin(min(1,(t-7.5)/.2)*math.pi/2)*(1 if t<7.95 else -1); py=8; pr=28
        if mood=='cross': px=sx*30; py=8
        if mood=='wow': rx=ry=76; pr=15; px=py=0
        d.ellipse(P(ex,ey,rx+9,ry+9),fill=col+(70,))
        d.ellipse(P(ex,ey,rx,ry),fill=col+(255,))
        d.ellipse(P(ex,ey+3,rx-11,ry-11),fill=(232,255,250,255))
        if mood=='stars':
            a0=(t-13.1)*4*sx
            star=[((ex-ox+(46 if i%2==0 else 20)*math.cos(a0+i*math.pi/5))*S,(ey-oy+(46 if i%2==0 else 20)*math.sin(a0+i*math.pi/5))*S) for i in range(10)]
            d.polygon(star,fill=(255,200,40,255))
        elif mood=='dizzy':
            pts=[((ex-ox+(a_*2.4)*math.cos(a_+(t-17.5)*11*sx))*S,(ey-oy+(a_*2.4)*math.sin(a_+(t-17.5)*11*sx))*S) for a_ in np.linspace(0,20,120)]
            d.line(pts,fill=(8,30,36,255),width=9*S,joint='curve')
        else:
            cx_,cy_=ex+px,ey+py
            d.ellipse(P(cx_,cy_,pr,pr),fill=(6,20,28,255))
            d.ellipse(P(cx_-pr*.34,cy_-pr*.38,pr*.34,pr*.34),fill=(255,255,255,255))
            d.ellipse(P(cx_+pr*.38,cy_+pr*.34,pr*.15,pr*.15),fill=(255,255,255,255))
    mc=(170,255,230,255); mx,my=540,1650
    if mood in ('wow','dizzy','cross'): d.ellipse(P(mx,my,17,20),outline=mc,width=9*S)
    elif mood in ('stars','joy'): d.pieslice(P(mx,my-14,44,38),0,180,fill=mc)
    elif mood=='side': d.line([(mx-ox-26)*S,(my-oy+6)*S,(mx-ox+26)*S,(my-oy-6)*S],fill=mc,width=10*S)
    else: d.arc(P(mx,my-16,34,26),25,155,fill=mc,width=10*S)
    lay.alpha_composite(im.resize((w,h),Image.LANCZOS),(ox,oy))
def body(im,t,age,level,fast):
    ll,lr=lift('l',t),lift('r',t)
    im.paste(TORSO,(540-TORSO.width//2,1545),TORSO)
    d=ImageDraw.Draw(im,'RGBA')
    d.ellipse([505,1700,575,1770],fill=(6,14,22),outline=(150,230,225,200),width=4)
    g_=17; d.ellipse([540-g_,1735-g_,540+g_,1735+g_],fill=(190,255,235,240))
    for k,x,sx,v,col in (('r',850,700,lr,R),('l',230,380,ll,L)):
        cy=1622-110*v
        d.line([sx,1640,x,cy+20],fill=(24,48,66,255),width=120)
        d.line([sx,1640,x,cy+20],fill=col+(110,),width=14)
        d.line([x+(60 if k=='r' else -60),cy+60,x+(75 if k=='r' else -75),2010-55*v],fill=(10,17,28,255),width=110)
        d.line([x+(95 if k=='r' else -95),cy+80,x+(112 if k=='r' else -112),2010-55*v],fill=col+(120,),width=8)
        if v>.05: put(im,BIG[k],x,cy,v*.35)
        im.paste(PAD[k],(int(x-PAD[k].width/2),int(cy-PAD[k].height/2)),PAD[k]); d=ImageDraw.Draw(im,'RGBA')
    lay=Image.new('RGBA',(W,H)); head(lay,0,0,t,9,0,False,face=False); cute(lay,t)
    part=lay.crop((180,1180,900,H)); part=part.crop((0,0,720,1840-1180-60))
    sm=part.resize((int(720*.64),int(part.height*.64)),Image.LANCZOS)
    im.paste(sm,(540-sm.width//2,1245),sm)
HX={'r':850,'l':230}; COL={'r':R,'l':L}; HY=1400; TOP=HZ+55; PK=1.7; LOOK=4*B
def at(k,u):
    sc=1/(1+PK*u); far=1/(1+PK); hx=HX[k]
    return 540+(hx-540)*(.16+.84*(sc-far)/(1-far)), TOP+(HY-TOP)*(sc-far)/(1-far), sc
def closure(k,t):
    c=0
    for h in VH[k]:
        d=t-h
        if -.075<d<=0: c=max(c,1+d/.075)
        elif 0<d<=.10: c=1
        elif .10<d<.23: c=max(c,1-(d-.10)/.13)
    return c
def text(d,y,s,size,col):
    f=F(size)
    while d.textlength(s,font=f)>980: size-=4; f=F(size)
    d.text((540,y),s,font=f,fill=col,anchor='mm',stroke_width=6,stroke_fill=(0,0,0))
SECT=[(0,'SHOULDER THE BEAT','LIFT THE SIDE THE BALL HITS'),(5,'RIGHT. LEFT.','ONE SHOULDER AT A TIME'),
      (10,'TWO BALLS?','LIFT BOTH: SHRUG!'),(15,'FASTER','DON\'T LOSE THE GROOVE')]
def frame(t):
    im=world(t); d=ImageDraw.Draw(im,'RGBA')
    for k in 'rl':
        x0,y0,_=at(k,1); x1,y1,_=at(k,0); col=COL[k]
        d.polygon([(x0-14,y0),(x0+14,y0),(x1+70,y1),(x1-70,y1)],fill=col+(24,))
        for e in (-1,1): d.line([x0+14*e,y0,x1+70*e,y1],fill=col+(75,),width=3)
    age=max(0,min([t-h for k_ in 'rl' for h in VH[k_] if h<=t+1e-6],default=9))
    body(im,t,age,max(float(ENV[int(round(t*FPS))%len(ENV)])**.6,1-age/.35),t>=15)
    d=ImageDraw.Draw(im,'RGBA')
    for k in 'rl':
        col=COL[k]; x1,y1,_=at(k,0); cy=y1-48
        d.ellipse([x1-66,cy-66,x1+66,cy+66],outline=col+(170,),width=5)
        nxt=min([h-t for h in VH[k] if h>t+1e-6],default=9); near=max(0,1-nxt/.55)
        if near:
            m=66+70*(1-near); d.ellipse([x1-m,cy-m,x1+m,cy+m],outline=(245,255,250,int(220*near)),width=5)
        for h in sorted(VH[k],reverse=True):
            dt=h-t
            if not -1e-6<dt<=LOOK: continue
            x,gy,sc=at(k,max(0,dt)/LOOK); r=52*sc+6; y=gy-48*sc; al=min(1,(1-dt/LOOK)*4)
            put(im,GL[k].resize((int(r*4.6),)*2),x,y,.8*al)
            put(im,NOTE[k].resize((int(2*r),)*2,Image.BILINEAR),x,y,al)
            d=ImageDraw.Draw(im,'RGBA')
            d.ellipse([x-r-3,y-r-3,x+r+3,y+r+3],outline=(245,255,250,int(240*al)),width=max(2,int(6*sc)))
        s=min([t-h for h in VH[k] if h<=t+1e-6],default=9); s=max(0,s)
        if s<.22:
            q=s/.22
            put(im,BIG[k],x1,cy,(1-q)*.45); d=ImageDraw.Draw(im,'RGBA')
            rr=58+80*ease(q); d.ellipse([x1-rr,cy-rr,x1+rr,cy+rr],outline=col+(int(255*(1-q)),),width=int(3+12*(1-q)))
            for m in range(10):
                an=m*math.pi/5; r0=72+75*ease(q)
                d.line([x1+r0*math.cos(an),cy+r0*math.sin(an),x1+(r0+28*(1-q))*math.cos(an),cy+(r0+28*(1-q))*math.sin(an)],fill=(235,255,250,int(255*(1-q))),width=6)
    _,title,sub=[s for s in SECT if t>=s[0]-1e-9][-1]
    text(d,350,title,150,INK); text(d,480,sub,62,L)
    d.rectangle([0,0,W*t/TOTAL,14],fill=R)
    return im
exec(audio)
rms=np.array([np.sqrt((au[int(i/FPS*SR):int((i+1.5)/FPS*SR)]**2).mean()) for i in range(600)])
ENV=np.clip((rms-np.percentile(rms,10))/(np.percentile(rms,96)-np.percentile(rms,10)),0,1)
if sys.argv[1]=='preview':
    ts=[0.3,4.7,7.7,11.0,13.5,15.4,18.0,19.3]
    sheet=Image.new('RGB',(W*len(ts),H))
    for j,x in enumerate(ts): sheet.paste(frame(x),(j*W,0))
    sheet.resize((W*len(ts)//3,H//3)).save('ps2.png'); sys.exit()
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','30','-i','-','-i','shoulder.wav','-c:v','libx264','-preset','medium','-b:v','1600k','-maxrate','2600k','-bufsize','5000k','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart','-shortest','tmp.mp4'],stdin=subprocess.PIPE)
for i in range(600): p.stdin.write(frame(i/FPS).tobytes())
p.stdin.close(); assert p.wait()==0
os.rename('tmp.mp4','shoulder-beat.mp4'); frame(.2).save('shoulder-beat-cover.jpg',quality=93)
