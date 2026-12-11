import os
import sys
sys.dont_write_bytecode = True
os.environ.setdefault('MPLCONFIGDIR', '/tmp/aim1_matplotlib')
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = pd.read_csv(ROOT / "data/reference/feature_definitions.csv")
FEATURES = DEFINITIONS.feature.tolist()
OUT = ROOT / 'results' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
frame = pd.read_csv(ROOT / 'data/analysis_inputs/january_december/features.csv')
labels = DEFINITIONS.set_index('feature').label.to_dict()
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9,
                     'axes.spines.top':False, 'axes.spines.right':False})

def save(fig, number):
    fig.savefig(OUT / f'Figure_{number}.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def histograms():
    groups = {
        'S3':['mct_cos','mct_sin','peak_cos','peak_sin','mct_rbar','peak_week_rbar'],
        'S5':['logv_mean','logv_sd','logv_skew','logv_excess_kurt'],
        'S7':['ls_annual_power','ls_semiannual_power','ls_peak_period'],
        'S9':[f'spline_c{i}' for i in (1,2,3,4,5,6,7,0)],
    }
    for number, columns in groups.items():
        ncols = 3 if number == 'S7' else (4 if number == 'S9' else 2)
        nrows = int(np.ceil(len(columns)/ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 2.9*nrows), squeeze=False, layout='constrained')
        for i, (ax, col) in enumerate(zip(axes.flat, columns)):
            values = frame[col].to_numpy()
            edges = (np.linspace(-1,1,16) if col.endswith(('_cos','_sin')) else
                     np.linspace(0,1,16) if col.endswith('rbar') else
                     np.linspace(frame[[f'spline_c{k}' for k in range(8)]].to_numpy().min(),
                                 frame[[f'spline_c{k}' for k in range(8)]].to_numpy().max(),16)
                     if col.startswith('spline') else np.histogram_bin_edges(values, bins=15))
            ax.hist(values, bins=edges, color='#b9b9b9', edgecolor='black', linewidth=.7)
            ax.set(xlabel=labels[col], ylabel='Locations')
            ax.set_title(chr(65+i), loc='left', weight='bold')
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        save(fig, number)


def feature_panels():
    for number, climate in [('S10', True), ('S11', False)]:
        fig, axes = plt.subplots(7, 4, figsize=(12,17), layout='constrained')
        classes = ['Tropical','Dry','Temperate','Continental']
        for ax, feature in zip(axes.flat, FEATURES):
            if climate:
                values = [frame.loc[frame.koppen_major.eq(c),feature].to_numpy() for c in classes]
                parts = ax.violinplot(values, showextrema=False)
                for body, color in zip(parts['bodies'], ['#2a83b8','#dc9135','#42a26b','#9364a7']):
                    body.set_facecolor(color); body.set_alpha(.75)
                for j, v in enumerate(values,1):
                    q = np.quantile(v,[.25,.5,.75])
                    ax.plot([j,j],[q[0],q[2]],color='black',lw=2)
                    ax.scatter([j],[q[1]],color='white',s=12,zorder=3)
                ax.set_xticks([1,2,3,4],['A','B','C','D'])
            else:
                ax.scatter(frame.latitude.abs(),frame[feature],s=7,alpha=.65,color='#286681',linewidths=0)
                ax.set_xlabel('Absolute latitude (degrees)')
            ax.set_ylabel(labels[feature])
        save(fig, number)
    table = pd.read_csv(ROOT / "results/tables/climate_associations/feature_latitude_correlations.csv")
    fig, ax = plt.subplots(figsize=(9,10),layout='constrained')
    for i, row in enumerate(table.itertuples()):
        color = '#2a6f97' if row.rho >= 0 else '#bb4430'
        ax.plot([row.ci_low,row.ci_high],[i,i],color=color)
        ax.scatter(row.rho,i,color=color,s=25)
    ax.set_yticks(range(28),[labels[f] for f in table.feature])
    ax.axvline(0,color='grey',lw=.8)
    ax.set(xlim=(-1,1),xlabel='Spearman correlation with absolute latitude (95% CI)')
    save(fig,'S12')


def dendrogram_plot():
    z = linkage(StandardScaler().fit_transform(frame[FEATURES]),method='ward')
    fig, (ax, strip) = plt.subplots(2,1,figsize=(12,6),height_ratios=[18,1],layout='constrained')
    d = dendrogram(z, ax=ax, no_labels=True, color_threshold=(z[-3,2]+z[-2,2])/2)
    for k in (2,3):
        height = (z[-k,2]+z[-k+1,2])/2
        ax.axhline(height,ls='--',color='grey',lw=.8,label=f'k = {k}')
    ax.set_ylabel('Ward linkage distance'); ax.legend(frameon=False)
    im = strip.imshow(frame.latitude.to_numpy()[d['leaves']][None,:],aspect='auto',cmap='coolwarm',vmin=-90,vmax=90)
    strip.set_yticks([]);strip.set_xticks([])
    fig.colorbar(im,ax=strip,orientation='horizontal',label='Latitude (degrees)',fraction=.8,pad=.4)
    save(fig,'4')


if __name__ == '__main__':
    histograms()
    feature_panels()
    dendrogram_plot()
