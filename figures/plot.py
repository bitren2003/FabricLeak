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
from matplotlib.patches import Rectangle, FancyArrowPatch
if __package__:
    from .four_series import figure2_values, COUNTS, COLUMNS, OUTSIDE
else:
    from four_series import figure2_values, COUNTS, COLUMNS, OUTSIDE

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

# Layout coordinates for Figures 1 and 2 are inches from the upper left.
INK, SEA, RUST, SLATE, PAPER, GRID = '#152f46', '#007a76', '#b74217', '#435763', '#ffffff', '#c1ced5'


class Layout:
    def __init__(self, height):
        self.fig = plt.figure(figsize=(WIDTH, height), dpi=125, facecolor=PAPER)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.set_axis_off()

    def text(self, x, y, value, color=INK, size=8.5, bold=False, align='left'):
        self.ax.text(x, y, value, ha=align, va='center', fontsize=size, color=color,
                     fontweight='bold' if bold else 'normal')

    def line(self, x, y, u, v, color=GRID, width=.65):
        self.ax.plot([x, u], [y, v], color=color, lw=width, zorder=0)

    def box(self, x, y, w, h, color, fill=PAPER, width=.85):
        self.ax.add_patch(Rectangle((x, y), w, h, ec=color, fc=fill, lw=width))

    def arrow(self, x, y, u, v, color=SLATE):
        self.ax.add_patch(FancyArrowPatch((x, y), (u, v), arrowstyle='-|>', mutation_scale=9,
                                          shrinkA=0, shrinkB=0, linewidth=1, color=color))


def fig1():
    view = Layout(5.46)
    txt, line, arrow, box = view.text, view.line, view.arrow, view.box
    txt(.045, .122, '(a)  Compare patch selectors at a fixed reuse count k', INK, 9.6, True)
    txt(.05, .39, '128 shared bank sources', SLATE, 8.5, True)
    txt(3.05, .39, 'Hold the panel fixed within each bank', SLATE, 8.5, True)
    for y, name, sub, color in [
            (.83, 'Greedy bank', 'Count patches per image', INK),
            (1.64, 'Matched random bank', 'Keep each image’s count', SEA)]:
        box(.055, y-.265, 1.94, .53, color)
        txt(1.025, y-.09, name, color, 8.8, True, 'center')
        txt(1.025, y+.109, sub, SLATE, 8.15, False, 'center')
        arrow(2., y, 2.23, y)
        box(2.25, y-.265, 2.03, .53, color)
        txt(3.265, y-.085, 'Direct FPR − excluded FPR', color, 8.18, True, 'center')
        txt(3.265, y+.109, 'Fixed test scores', SLATE, 8.23, False, 'center')

    # One continuous path joins the two gap boxes. Only the outgoing branch
    # has an arrowhead at the interaction box.
    view.ax.plot([4.28, 4.68, 4.68, 4.28], [.83, .83, 1.64, 1.64],
                 color=SLATE, lw=1, solid_joinstyle='miter', solid_capstyle='butt',
                 zorder=0, gid='gap-connector')
    arrow(4.68, 1.235, 4.95, 1.235)
    arrow(1.025, 1.105, 1.025, 1.36, SEA)
    box(4.97, .83, 1.37, .81, INK, INK)
    txt(5.655, 1.02, 'Interaction', PAPER, 8.8, True, 'center')
    txt(5.655, 1.22, 'Greedy gap', PAPER, 8.5, False, 'center')
    txt(5.655, 1.425, '− matched gap', PAPER, 8.5, False, 'center')
    line(.04, 2.033, 6.35, 2.033, SLATE)
    txt(.045, 2.218, '(b)  Calibrate each fixed bank with 28 normal images', INK, 9.6, True)

    def square(x, y, in_bank, exclude):
        box(x, y-.056, .069, .112, RUST if in_bank else SEA, RUST if in_bank else PAPER,
            .55 if in_bank else .8)
        if exclude:
            view.ax.plot([x+.004, x+.065], [y+.048, y-.048], color=PAPER, lw=.92)

    panels = [('I0', 'Outside', 0), ('R24', 'Mixed', 24), ('R28', 'Direct', 28), ('E28', 'Excluded', 28)]
    for k, (code, kind, count) in enumerate(panels):
        y = 2.57 + .254*k
        txt(.06, y, code, INK, 8.38, True)
        txt(.46, y, kind)
        for i in range(28):
            square(1.46 + .087*i, y, i < count, k == 3)
        txt(4.075, y, 'Search all patches' if k < 3 else 'Skip own patches', INK, 8.5)
    for i, (x, name) in enumerate([(1.46, 'Outside bank'), (2.66, 'In bank'), (3.55, 'Exclude own patches')]):
        square(x, 3.64, i > 0, i == 2)
        txt(x+.135, 3.64, name, SLATE, 8.32)
    line(.04, 3.816, 6.35, 3.816, SLATE)
    txt(.045, 4.005, '(c)  Rebuild the bank with a budget of 128 normal images', INK, 9.6, True)
    for x, name in [(.06, 'Allocation'), (1.46, 'Bank membership'), (6.29, 'Retained patches')]:
        txt(x, 4.278, name, SLATE, 8.45, True, 'right' if x > 5 else 'left')
    for j, (name, count) in enumerate([('Reserve 28', '7,840'), ('Include all', '10,035'),
                                       ('Equal capacity', '7,840')]):
        y = 4.55 + .346*j
        txt(.06, y, name)
        box(1.46, y-.122, 2.45, .244, INK, INK)
        txt(2.685, y, '100 in bank', PAPER, 8.3, True, 'center')
        box(3.94, y-.122, .688, .244, RUST if j else SEA, RUST if j else PAPER)
        txt(4.284, y, '28 in' if j else '28 out', PAPER if j else SEA, 8.28, True, 'center')
        txt(6.29, y, count, INK, 8.55, True, 'right')
    export(view.fig, 1)


def fig2():
    # Match on full keys. A missing series must not silently disappear.
    values = figure2_values(read('composition'))
    pd.testing.assert_frame_equal(values, read('Fig2_values'), check_exact=False, atol=1e-10, rtol=0)
    fpr = values[COLUMNS].to_numpy()
    prob = values[OUTSIDE].to_numpy()
    delta = values.delta_pp.to_numpy()
    view = Layout(5.64)
    txt, line = view.text, view.line
    colors = [RUST, RUST, SEA, SEA]
    marks = ['o', 's', '^', 'D']

    def mark(x, y, i):
        view.ax.plot(x, y, ls='none', ms=5.2 if i != 3 else 4.8, mec=colors[i],
                     mfc=PAPER if i % 2 else colors[i], mew=1., marker=marks[i], clip_on=False)

    labels = ['Greedy direct', 'Greedy excluded', 'Matched direct', 'Matched excluded']
    for i, (x, name) in enumerate(zip([.12, 1.58, 3.21, 4.74], labels)):
        mark(x, .15, i)
        txt(x+.105, .15, name, INK, 8.32)
    for x, name in [(.36, 'In / out'), (1.91, '(a)  False-positive rate (%)'),
                    (3.40, 'Δ (pp)'), (5.015, '(b)  Outside maximum (%)')]:
        meta = x in [.36, 3.40]
        txt(x, .51, name, SLATE if meta else INK, 8.45 if meta else 9., True, 'center')
    for left, width, maximum in [(.755, 1.785, 80), (3.945, 1.805, 100)]:
        for v in range(0, maximum+1, 20):
            x = left + v*width/maximum
            line(x, .96, x, 5.555, '#c8d5d8', .53)
            txt(x, .792, str(v), SLATE, 8.14, False, 'center')
    for j, k in enumerate(COUNTS):
        top = .955 + j*.575
        line(.045, top, 6.35, top, SLATE if not j else GRID, .68)
        txt(.36, top+.287, f'{k} / {28-k}', INK, 8.32, k in (14, 28), 'center')
        txt(3.40, top+.287, f'{delta[j]:.2f}', INK, 8.85, True, 'center')
        for i in range(4):
            y = top + .087 + i*.134
            mark(.755 + fpr[j, i]*1.785/80, y, i)
            txt(3.005, y, f'{fpr[j, i]:.2f}', colors[i], 8.1, False, 'right')
            if k < 28:
                mark(3.945 + prob[j, i]*1.805/100, y, i)
                txt(6.34, y, f'{prob[j, i]:.2f}', colors[i], 8.1, False, 'right')
        if k == 28:
            txt(5.02, top+.287, 'No outside image', SLATE, 8.4, False, 'center')
    line(.045, 5.555, 6.35, 5.555, SLATE)
    export(view.fig, 2)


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
