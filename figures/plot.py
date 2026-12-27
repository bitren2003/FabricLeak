"""Render five paper figures offline from the numeric CSV files in data/.

Usage: python -B plot.py
Optional: python -B plot.py 3 5  (render just those figures)
Each page is 6.40 inches wide. The SVG text remains editable, the PDF embeds
TrueType fonts, and the raster export uses 600 pixels/inch with no alpha channel.
"""
from pathlib import Path
from argparse import ArgumentParser
import struct
import zlib
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
OUT = BASE / 'export'
WIDTH, DPI = 6.40, 600
NAVY, TEAL, RED, WHITE, GRAY = '#152f46', '#007a76', '#bd451c', '#ffffff', '#435763'
mpl.rcParams.update({
    'font.family':'DejaVu Sans', 'font.size':8.5, 'axes.labelsize':8.5,
    'xtick.labelsize':8.25, 'ytick.labelsize':8.25, 'legend.fontsize':8.25,
    'axes.edgecolor':GRAY, 'axes.linewidth':.75, 'axes.spines.top':False,
    'axes.spines.right':False, 'text.color':NAVY, 'axes.labelcolor':NAVY,
    'axes.grid':False, 'xtick.color':NAVY, 'ytick.color':NAVY,
    'xtick.major.width':.75, 'ytick.major.width':.75,
    'xtick.major.size':3, 'ytick.major.size':3, 'legend.frameon':False,
    'pdf.fonttype':42, 'svg.fonttype':'none', 'svg.hashsalt':'seam-figures',
    'figure.facecolor':WHITE, 'axes.facecolor':WHITE, 'savefig.facecolor':WHITE,
    'path.simplify':False, 'mathtext.fontset':'dejavusans',
})

def read(name):
    return pd.read_csv(DATA / (name + '.csv'), float_precision='round_trip')

def page(height):
    return plt.figure(figsize=(WIDTH, height), dpi=120)

def panel(fig, x, y, w, h):
    # Physical dimensions make the final font sizes and inter-panel gaps explicit.
    H = fig.get_figheight()
    return fig.add_axes([x / WIDTH, y / H, w / WIDTH, h / H])

def label(fig, x, y, text, color=NAVY, size=8.5, bold=False, ha='left'):
    return fig.text(x/WIDTH, y/fig.get_figheight(), text, ha=ha, va='center',
                    fontsize=size, color=color, weight='bold' if bold else 'regular')

def title(fig, x, y, s):
    label(fig, x, y, s, size=9.5, bold=True)

def rgb_png(fig, path):
    # Agg's usual PNG writer includes alpha even for an opaque white page.
    # Write lossless RGB scan lines with a standard pHYs resolution field.
    fig.set_dpi(DPI)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:,:,:3]
    height, width = rgb.shape[:2]
    def chunk(kind, payload):
        return (struct.pack('>I',len(payload)) + kind + payload +
                struct.pack('>I', zlib.crc32(kind + payload)))
    rows = np.zeros((height, 1+width*3), np.uint8)
    rows[:,1:] = rgb.reshape(height, -1)
    ppm = round(DPI / .0254)
    png = (b'\x89PNG\r\n\x1a\n' +
           chunk(b'IHDR', struct.pack('>2I5B',width,height,8,2,0,0,0)) +
           chunk(b'pHYs', struct.pack('>2IB',ppm,ppm,1)) +
           chunk(b'IDAT', zlib.compress(rows.tobytes(), 8)) +
           chunk(b'IEND', b''))
    path.write_bytes(png)

def export(fig, n):
    # The page geometry must be identical across formats. Do not crop to text.
    OUT.mkdir(exist_ok=True)
    stem = OUT / f'Fig{n}'
    fig.savefig(stem.with_suffix('.pdf'), metadata={'CreationDate':None})
    fig.savefig(stem.with_suffix('.svg'), metadata={'Date':None})
    rgb_png(fig, stem.with_suffix('.png'))
    print(f'{stem.name}: {WIDTH:.2f} x {fig.get_figheight():.2f} in.')
    plt.close(fig)

def point_key(a, x, y, label_text, color, symbol, fill=True):
    a.plot(x, y, ls='none', marker=symbol, ms=5.3, mec=color,
           mfc=color if fill else WHITE, mew=1.05, clip_on=False)
    a.text(x+.10, y, label_text, va='center', fontsize=8.25)

def fig1():
    fig = page(3.55)
    ax = panel(fig, 0,0,WIDTH,3.55)
    ax.set(xlim=(0,WIDTH),ylim=(0,3.55))
    ax.axis('off')
    title(fig, .05, 3.425, '(a)  Fixed bank and test scores')
    for x, text in [(.06,'Calibration'), (1.48,'28 normal images'), (4.10,'Patches searched')]:
        label(fig,x,3.13,text,GRAY,8.5,True)
    def box(x,y,inside,excluded=False,w=.070):
        # Filled boxes denote in-bank images, outlines denote outside images.
        ax.add_patch(Rectangle((x,y-.057),w,.114,facecolor=RED if inside else WHITE,
                               edgecolor='none' if inside else TEAL,lw=.8))
        if excluded:
            ax.plot([x+.005,x+w-.005],[y-.047,y+.047],c=WHITE,lw=.85)
    for row, (name, k) in enumerate([('I0    Outside',0),('R24  Mixed',24),
                                     ('R28  Direct',28),('E28  Excluded',28)]):
        y=2.87-.257*row
        code, name = name.split()
        label(fig,.06,y,code,bold=True,size=8.35)
        label(fig,.45,y,name)
        for j in range(28):
            box(1.48 + .087*j, y, j<k, row==3)
        label(fig,4.10,y,'All except own patches' if row==3 else 'All retained patches')
    for x, text, code in [(1.48,'Outside bank',0),(2.66,'In bank',1),(3.52,'Exclude own patches',2)]:
        box(x,1.82, bool(code), code==2)
        label(fig,x+.135,1.82,text,GRAY,8.25)
    ax.plot([.05,6.35],[1.64,1.64],c=GRAY,lw=.72)
    title(fig,.05,1.45,'(b)  Fixed acquisition of 128 normal images')
    for x,text,align in [(.06,'Allocation','left'),(1.48,'Bank membership','left'),(6.27,'Retained patches','right')]:
        label(fig,x,1.16,text,GRAY,8.5,True,align)
    for j,(text,n) in enumerate([('Reserve 28',7840),('Include all',10035),('Equal capacity',7840)]):
        y=.889-j*.334
        label(fig,.06,y,text)
        # The two sections are proportional to 100 and 28, respectively.
        x=1.48
        for count, col, txt in [(100,NAVY,'100 in bank'),
                                (28,RED if j else WHITE,'28 in' if j else '28 out')]:
            w=3.18*count/128
            ax.add_patch(Rectangle((x,y-.126),w-.014,.252,facecolor=col,
                                   edgecolor=TEAL if col==WHITE else 'none',lw=.86))
            label(fig,x+w/2-.007,y,txt,TEAL if col==WHITE else WHITE,8.25,True,'center')
            x+=w
        label(fig,6.27,y,f'{n:,}',NAVY,8.6,True,'right')
    export(fig,1)

def fig2():
    fig=page(3.58)
    d=read('composition')
    ks=np.array([0,1,7,14,21,24,27,28])
    opts=[('greedy10','R',RED,'o','Greedy direct',-.27),
          ('matched10','R',NAVY,'^','Matched direct',0),
          ('greedy10','E',TEAL,'s','Greedy excluded',.27)]
    title(fig,.73,3.44,'(a)  False-positive rate (%)')
    title(fig,3.62,3.44,'(b)  Outside maximum (%)')
    label(fig,.56,3.44,'In / out',GRAY,8.35,True,'right')
    for j,(left,xmax) in enumerate([(.72,80),(3.61,100)]):
        ax=panel(fig,left,.6,2.62,2.65)
        ax.set(xlim=(-3,xmax+3),ylim=(7.54,-.54),xticks=range(0,xmax+1,20),yticks=[])
        ax.spines['left'].set_visible(False)
        # Categorical rows avoid interpolating untested reuse counts.
        for i,k in enumerate(ks):
            if j==0:
                ax.text(-.062,i,f'{k} / {28-k}',transform=ax.get_yaxis_transform(),
                        va='center',ha='right',fontsize=8.5)
        for selection, arm, color, shape, text, offset in opts:
            q=d[(d.method==selection) & (d.protocol==arm)].set_index('k').loc[ks]
            x=q.fpr_pct.to_numpy() if j==0 else 100*q.outside_max_prob.to_numpy()[:-1]
            y=np.arange(len(x))+offset
            ax.scatter(x,y,s=21,marker=shape,facecolors=color if shape!='s' else WHITE,
                       edgecolors=color,lw=.88,zorder=3,label=text)
            if shape=='o':
                for i,val in enumerate(x):
                    if ks[i] < (14 if j==0 else 24): continue
                    left_label=val>64
                    ax.annotate(f'{val:.2f}',(val,y[i]),xytext=(-5 if left_label else 5,0),
                                textcoords='offset points',color=color,fontsize=8.2,
                                va='center',ha='right' if left_label else 'left',weight='bold')
        if j==1:
            ax.text(50,7,'No outside image',ha='center',va='center',color=GRAY)
    fig.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.51,.037),
               ncol=3,handlelength=1,handletextpad=.45,columnspacing=2.1)
    export(fig,2)

def fig3():
    fig=page(2.53)
    d=read('positions')
    ratios=read('sorted_ratios')
    # A monotonic-lightness scale and a single common color key preserve
    # the large difference between the two selectors in monochrome.
    cmap=LinearSegmentedColormap.from_list('selection',[WHITE,'#abdcd5',TEAL,NAVY])
    norm=Normalize(vmin=0,vmax=56)
    for j,(method,x,ttl) in enumerate([('greedy10',.29,'(a)  Greedy'),
                                       ('matched10',1.99,'(b)  Matched')]):
        title(fig,x,2.39,ttl)
        a=panel(fig,x,.855,1.345,1.345)
        mat=d[d.method==method].pivot(index='row',columns='col',values='count').to_numpy()
        assert mat.shape==(28,28) and mat.sum()==100*10035
        counts=100*mat/12800
        # Use individual vector cells with small edge overlap to avoid white seams.
        m=a.pcolormesh(np.arange(29)-.5,np.arange(29)-.5,counts,shading='flat',
                       edgecolors='face',lw=.53,cmap=cmap,norm=norm)
        a.set(xticks=[0,9,18,27],yticks=[0,9,18,27],xlim=(-.5,27.5),ylim=(27.5,-.5))
        a.tick_params(pad=2,length=2.7)
        for spine in a.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.65)
    cb=fig.colorbar(m,cax=panel(fig,.31,.425,3,.083),orientation='horizontal',
                    ticks=[0,14,28,42,56])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.solids.set_linewidth(.64)
    cb.ax.tick_params(pad=2,length=2)
    label(fig,1.81,.085,'Patches retained at each position (%)',size=8.3,ha='center')

    title(fig,3.91,2.39,'(c)  Cumulative share (%)')
    a=panel(fig,3.965,.465,2.265,1.735)
    a.set(xlim=(0,1.023),ylim=(-2.4,103),xticks=[0,.2,.4,.6,.8,1],yticks=[0,25,50,75,100])
    a.set_xlabel('Direct score / excluded score')
    a.axvline(.9,c=GRAY,lw=.85,ls=(0,(2,2)))
    for name,method,col,ls,marker,expect in [
            ('Greedy','greedy10',RED,'-','o',12170),
            ('Matched','matched10',NAVY,(0,(4,2)),'^',1658)]:
        vals=ratios[method].to_numpy()
        assert len(vals)==12800 and np.all(vals[1:]>=vals[:-1]) and vals[-1]==1
        # Compress exact ties only. The right-continuous step includes the jump at 1.
        vals,freq=np.unique(vals,return_counts=True)
        pct=100*freq.cumsum()/freq.sum()
        ix=np.searchsorted(vals,.9,side='right')-1
        assert freq[:ix+1].sum()==expect
        a.step(np.r_[0,vals,1.023],np.r_[0,pct,100],where='post',c=col,ls=ls,lw=1.42,
               label=f'{name}   {pct[ix]:.2f}%')
        a.plot(.9,pct[ix],ms=4.7,mec=WHITE,mew=.65,mfc=col,marker=marker,ls='none')
    a.legend(loc='upper left',borderaxespad=.14,handlelength=1.44,handletextpad=.47,
             title='Ratio ≤ 0.90',title_fontsize=8.3,alignment='left')
    export(fig,3)

def fig4():
    fig=page(3.62)
    data=read('settings')
    groups=list('ABCEFGHIJK')
    labels=['Cotton','Linen','Denim','Polyester','Satin','Chiffon','Nylon','Jacquard','Oxford','Coated polyester']
    # Each cell is an all-query contribution (cell indicator times the
    # per-query interaction). No renormalization by cell count is applied.
    cols=['Both','G_only','M_only','Neither']
    data['delta']=data[cols].sum(axis=1)
    assert data.groupby(['group','model']).size().eq(5).all()
    fpr=data.groupby('group')[['G_only','delta']].mean().loc[groups]
    rec=data.groupby(['group','model'])['recall_change_pp'].mean().unstack().loc[groups]
    rec['mean']=rec.mean(axis=1)
    np.testing.assert_allclose(fpr.mean(),[55.96802240,67.09162006],atol=1e-5,rtol=0)
    title(fig,1.40,3.49,'(a)  FPR interaction (pp)')
    title(fig,3.98,3.49,'(b)  Recall change (pp)')
    label(fig,.045,3.49,'Fabric',size=9.5,bold=True)
    # Two compact, panel-specific legends use redundant marker shape and fill.
    keys=panel(fig,0,0,WIDTH,3.62)
    keys.set(xlim=(0,WIDTH),ylim=(0,3.62))
    keys.axis('off')
    point_key(keys,1.48,3.205,'Total',NAVY,'D')
    point_key(keys,2.05,3.205,'Greedy-only contribution',TEAL,'s',False)
    point_key(keys,4.06,3.205,'RN18',RED,'o')
    point_key(keys,4.75,3.205,'WR50',TEAL,'^',False)
    point_key(keys,5.47,3.205,'Mean',NAVY,'D')
    a=panel(fig,1.40,.32,2.25,2.728)
    b=panel(fig,3.98,.32,2.255,2.728)
    for ax in (a,b):
        ax.set(ylim=(9.61,-.61),yticks=[])
        ax.spines['left'].set_visible(False)
    a.set(xlim=(0,90),xticks=[0,20,40,60,80])
    b.set(xlim=(-13.5,14.5),xticks=[-10,-5,0,5,10])
    b.axvline(0,c=GRAY,lw=.85,ls=(0,(3,2)))
    for i,(g,nm) in enumerate(zip(groups,labels)):
        ty=.32+2.728*(9.61-i)/10.22
        label(fig,.04,ty,g,bold=True,size=8.3)
        label(fig,.217,ty,nm,size=8.25)
        x,y=fpr.loc[g,['G_only','delta']]
        a.plot([x,y],[i,i],c=GRAY,lw=1.02,zorder=1)
        a.plot(x,i,ls='none',marker='s',ms=5.5,mew=1.25,mfc=WHITE,mec=TEAL)
        a.plot(y,i,ls='none',marker='D',ms=5.5,mew=.62,mfc=NAVY,mec=WHITE)
        # The short slanted connector joins means from the same fabric.
        # The pooled diamond is its midpoint because both encoders have five draws.
        b.plot([rec.at[g,'res'],rec.at[g,'wide']],[i-.31,i+.31],lw=.73,color=GRAY,zorder=1)
        b.plot(rec.at[g,'res'],i-.31,ls='none',marker='o',ms=4.5,mew=.66,mfc=RED,mec=RED)
        b.plot(rec.at[g,'wide'],i+.31,ls='none',marker='^',ms=4.75,mew=.95,mfc=WHITE,mec=TEAL)
        b.plot(rec.at[g,'mean'],i,ls='none',marker='D',ms=4.72,mew=.66,mfc=NAVY,mec=WHITE)
    export(fig,4)

def fig5():
    fig=page(2.87)
    pairs=['EI','EE','II']
    z=read('directions').set_index('comparison').loc[pairs]
    v=read('verification')
    np.testing.assert_allclose(z.hidden_loss.iloc[1:],z.hidden_gain.iloc[1:])
    title(fig,.365,2.736,'(a)  Both directions, ten groups')
    title(fig,3.673,2.736,'(b)  Losses, nine groups')
    a=panel(fig,.373,.515,2.59,1.72)
    b=panel(fig,3.67,.515,2.55,1.72)
    for ax in (a,b):
        ax.set(ylim=(0,40),yticks=[0,10,20,30,40])
    label(fig,.365,2.466,'Joint probability (%)',size=8.3,color=GRAY)
    label(fig,3.673,2.466,'Joint probability (%)',size=8.3,color=GRAY)
    # Each bar uses ALL ordered panel pairs as denominator, including pairs
    # with different normal decisions, in the ten-group panel.
    j=np.arange(3)
    a.set(xlim=(-.51,2.51), xticks=j, xticklabels=pairs)
    for offset,col,text,fill in [(-.21,'hidden_loss','Loss',True),(.21,'hidden_gain','Gain',False)]:
        a.bar(j+offset,z[col].to_numpy(),width=.33,facecolor=RED if fill else WHITE,
              edgecolor=RED if fill else TEAL,lw=1.05,label=text)
        for x,y in zip(j+offset,z[col]):
            a.text(x,y+1.18,f'{y:.2f}',color=RED if fill else TEAL,va='bottom',ha='center',fontsize=8.1)
    a.legend(loc='upper center',ncol=2,handlelength=1.05,handletextpad=.5,columnspacing=1.5,
             borderaxespad=.26)
    a.set_xlabel('Ordered panel pair')
    # At each integer r, sample r normal queries without replacement, holding
    # the nine eligible groups fixed. Calibration always uses 28 images.
    for code,shape,color,style,full in [('EI','o',RED,'-',True),('EE','s',TEAL,(0,(4,2)),False),
                                      ('II','^',NAVY,(0,(1.2,1.65)),True)]:
        w=v[v.pair==code].sort_values('r')
        assert list(w.r)==list(range(1,12))
        b.plot(w.r,w.joint,color=color,marker=shape,ls=style,mec=color,
               mfc=color if full else WHITE,ms=4.2,mew=.88,lw=1.3,label=code)
    b.set(xlim=(.62,11.4),xticks=[1,3,5,7,9,11],xlabel='Normal queries per group')
    b.legend(loc='lower center',ncol=3,handlelength=1.7,handletextpad=.45,columnspacing=.8,
             borderaxespad=.13)
    export(fig,5)

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('figures',nargs='*',type=int)
    args=p.parse_args()
    draws={1:fig1,2:fig2,3:fig3,4:fig4,5:fig5}
    for number in args.figures or draws:
        draws[number]()
