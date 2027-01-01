"""Mac viewer for the existing PPO policies. Physics and sensor data come from PBEnv."""
from pathlib import Path
import argparse
import math
import os
import sys
import time
import tkinter as tk
from tkinter import ttk

os.environ.pop('AOA_PB_FAKE', None)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'exp')]
import numpy as np
import pybullet as bullet
from PIL import Image, ImageDraw, ImageFont, ImageTk
import demo_show as demo
from pb_env import PBEnv

LABELS = ('S1  简单静态', 'S2  复杂静态', 'S3  动态障碍')
OUTCOMES = {'success':'到达目标', 'collision':'发生碰撞', 'timeout':'超时'}
W, H = 640, 540

class Episode(PBEnv):
    """The training environment auto-resets. Retain the last pose for the viewer."""
    hold = False
    def __init__(self, scene, seed, use_apf=False):
        cfg = dict(demo.run3d.ENV_CFG, max_steps=800)
        cfg.update(demo.SCEN_OVERRIDES[scene])
        self.agent = demo.APF() if use_apf else demo.load_policy(scene, 0)[0]
        self.use_apf = use_apf
        self.seed = seed
        super().__init__(1, scene, 'composite', seed, cfg, gui=False, drive='joint')
        # Use the same first episode as demo_show.main, including its explicit reset.
        self.reset([0])
        self.hold = True
        self.track = [tuple(self.pos[0])]
        self.result = ''
        assert self._raw is bullet and bullet.isConnected(self.cid)

    def reset(self, idx):
        if not self.hold:
            return super().reset(idx)

    def advance(self):
        if self.result:
            return
        act = self.agent.act(self) if self.use_apf else self.agent.act(self.obs(), deterministic=True)[0]
        _, _, done, info = self.step(np.asarray(act).reshape(1, 2))
        self.track.append(tuple(self.pos[0]))
        if done[0]:
            self.result = next(name for name in OUTCOMES if info[name][0])
            assert np.allclose(self.pos[0], info['final_pos'][0])

    @property
    def distance(self):
        return float(np.linalg.norm(self.pos[0] - self.goal[0]))

    def frame(self, top=False, lidar=True):
        # Project the path and true ray hits with the same camera matrices as TinyRenderer.
        view = bullet.computeViewMatrixFromYawPitchRoll([0,0,0], 11.4 if top else 12.1,
                                                        0, -89.99 if top else -64, 0, 2)
        proj = bullet.computeProjectionMatrixFOV(55, W/H, .10, 48)
        _, _, rgba, _, _ = self.p.getCameraImage(W, H, view, proj,
                             renderer=bullet.ER_TINY_RENDERER, shadow=0,
                             lightDirection=[-3,-2,7], lightAmbientCoeff=.68, lightDiffuseCoeff=.42)
        image = Image.fromarray(np.asarray(rgba, dtype=np.uint8).reshape(H,W,4)[:,:,:3].copy())
        draw = ImageDraw.Draw(image, "RGBA")
        vp = np.array(proj).reshape(4,4).T @ np.array(view).reshape(4,4).T
        def xy(points,z=0.035):
            pts = np.asarray(points).reshape(-1,2)
            clip = np.c_[pts, np.full(len(pts),z), np.ones(len(pts))] @ vp.T
            return [tuple(pt) for pt in (clip[:,:2]/clip[:,3:4]*[1,-1]+1)*[W/2,H/2]]
        trail = xy(self.track)
        blue = '#125CBE'
        if len(trail)>1:
            draw.line(trail,fill='#F5FAFF',width=5,joint='curve')
            draw.line(trail,fill=blue,width=3,joint='curve')
        x,y = trail[0]
        draw.ellipse((x-4,y-4,x+4,y+4),fill='white',outline=blue,width=2)
        x,y = xy(self.goal)[0]
        draw.ellipse((x-13,y-10,x+13,y+10),outline='#008151',width=2)
        x,y = xy(self.pos,.25)[0]
        if lidar:
            angles = self.beam_ang+self.th[0]
            ends = self.pos[0] + self.lidar[0,:,None]*np.c_[np.cos(angles),np.sin(angles)]
            for dist,(a,b) in zip(self.lidar[0],xy(ends,.25)):
                if dist < self.cfg['lidar_max']-1e-5:
                    draw.line((x,y,a,b),fill=(178,46,41,117),width=1)
                    draw.ellipse((a-2,b-2,a+2,b+2),fill='#C13531')
        draw.ellipse((x-13,y-13,x+13,y+13),outline=blue,width=2)
        return image

def report(e):
    return f"{e.scenario} seed={e.seed} {'APF' if e.use_apf else 'PPO'} {e.result} steps={e.t[0]} path={e.path[0]:.2f}m remaining={e.distance:.3f}m"

def record(dst):
    e=Episode('S2',2)
    try:
        frames=[]
        path='/System/Library/Fonts/STHeiti Medium.ttc'
        font=ImageFont.truetype(path,18)
        small=ImageFont.truetype(path,15)
        while True:
            if e.t[0]%2==0 or e.result:
                im=Image.new('RGB',(W,H+92),'#102942')
                im.paste(e.frame(),(0,46))
                d=ImageDraw.Draw(im)
                d.text((18,12),'PPO   /   S2  复杂静态障碍',font=font,fill='white')
                d.text((W-18,23),OUTCOMES.get(e.result,'避障中'),font=font,fill='#75E9BF',anchor='rm')
                d.text((18,H+69),f'步数  {e.t[0]:03d}        路程  {e.path[0]:.2f} m        距目标  {e.distance:.2f} m',font=small,fill='white',anchor='lm')
                d.text((W-18,H+69),'PyBullet  /  Mac',font=small,fill='#B9CCDD',anchor='rm')
                frames.append(im)
            if e.result:break
            e.advance()
        print(report(e))
        frames[0].save(dst,save_all=True,append_images=frames[1:],loop=0,
                       duration=[650]+[160]*(len(frames)-2)+[1800],disposal=2)
    finally:e.close()

class Viewer:
    def __init__(self,root):
        self.root=root
        root.title('PPO 机器人避障   ·   PyBullet')
        root.resizable(False,False)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.configure(bg='#F7F9FC')
        self.e=None
        self.job=None
        self.playing=False
        self.image=tk.Label(root,bd=0,highlightthickness=0)
        self.image.grid(row=0,column=0)
        pane=tk.Frame(root,bg='#F7F9FC',padx=20,pady=15)
        pane.grid(row=0,column=1,sticky='ns')
        def label(text,size=13,bold=False,color='#43566C',gap=0):
            w=tk.Label(pane,text=text,font=('PingFang SC',size,'bold' if bold else 'normal'),
                       bg='#F7F9FC',fg=color,anchor='w',justify='left')
            w.pack(fill='x',pady=(gap,2))
            return w
        self.state=label('准备就绪',20,True,'#1358A2')
        label('地图与控制方式',gap=9)
        def choice(values,default,callback):
            w=ttk.Combobox(pane,values=values,state='readonly',width=20)
            w.current(default)
            w.pack(fill='x',pady=(0,5))
            w.bind('<<ComboboxSelected>>',callback)
            return w
        self.scn=choice(LABELS,1,self.reload)
        self.policy=choice(('PPO  已训练模型','APF  人工势场法'),0,self.reload)
        self.seed=choice(tuple('地图种子  '+str(i) for i in range(100)),2,self.reload)
        label('视角与速度',gap=5)
        self.view=choice(('三维视角','正上方'),0,self.paint)
        self.speed=choice(('0.5 倍速','1 倍速','2 倍速','4 倍速'),1,None)
        self.beams=tk.BooleanVar(value=True)
        ttk.Checkbutton(pane,text='显示雷达命中点',variable=self.beams,command=self.paint).pack(anchor='w')
        self.stats=label('',14,True,'#152E46',12)
        label('蓝色为行驶轨迹，绿色为目标',12,gap=6)
        self.play=ttk.Button(pane,text='开始演示',command=self.toggle)
        self.play.pack(fill='x',pady=(12,4))
        ttk.Button(pane,text='重置地图',command=self.reload).pack(fill='x')
        root.bind('<space>',lambda event:self.toggle())
        root.bind('<Escape>',lambda event:self.close())
        self.reload()

    def reload(self,event=None):
        self.pause()
        if self.e is not None:self.e.close()
        self.e=Episode(self.scn.get()[:2],self.seed.current(),bool(self.policy.current()))
        self.paint()

    def pause(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job=None
        self.playing=False

    def toggle(self):
        if self.playing:
            self.pause()
            self.paint()
            return
        if self.e.result:self.reload()
        self.playing=True
        self.tick()

    def tick(self):
        self.job=None
        t0=time.monotonic()
        self.e.advance()
        if self.e.result:
            self.playing=False
            print(report(self.e),flush=True)
        self.paint()
        if self.playing:
            delta=self.e.cfg['dt']/(.5,1.,2.,4.)[self.speed.current()]-(time.monotonic()-t0)
            self.job=self.root.after(max(1,round(1000*delta)),self.tick)

    def paint(self,event=None):
        e=self.e
        self.photo=ImageTk.PhotoImage(e.frame(self.view.current()==1,self.beams.get()))
        self.image.configure(image=self.photo)
        status=OUTCOMES.get(e.result,'运行中' if self.playing else '已暂停' if e.t[0] else '准备就绪')
        self.state.configure(text=status,fg='#09805B' if e.result=='success' else '#B33B35' if e.result else '#1358A2')
        self.play.configure(text='暂停' if self.playing else '再跑一次' if e.result else '继续演示' if e.t[0] else '开始演示')
        self.stats.configure(text=f'控制步数     {e.t[0]}\n行驶距离     {e.path[0]:.2f} m\n距目标         {e.distance:.2f} m')

    def close(self):
        self.pause()
        if self.e is not None:self.e.close()
        self.root.destroy()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--record',type=Path)
    ap.add_argument('--selftest',action='store_true')
    args=ap.parse_args()
    if args.record:record(args.record)
    else:
        root=tk.Tk()
        if args.selftest:root.withdraw()
        ui=Viewer(root)
        if args.selftest:
            root.update_idletasks()
            print('Tk',root.tk.call('tk','windowingsystem'),root.winfo_reqwidth(),root.winfo_reqheight())
            ui.toggle()
            ui.toggle()
            assert not ui.playing and ui.e.t[0]==1
            ui.speed.current(3)
            root.after(10,ui.toggle)
            def check_done():
                if ui.e.result:root.quit()
                else:root.after(50,check_done)
            root.after(25,check_done)
            root.after(30000,root.quit)
            root.mainloop()
            assert ui.e.result=='success'
            ui.view.current(1)
            ui.scn.current(2)
            ui.reload()
            assert ui.e.K==6 and ui.e.sc['n_dyn']==3 and ui.e.t[0]==0
            ui.close()
            print('UI test passed')
        else:root.mainloop()
