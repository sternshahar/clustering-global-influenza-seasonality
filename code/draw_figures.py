import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
os.environ.setdefault('MPLCONFIGDIR', '/tmp/aim1_matplotlib')
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
ASSIGNMENTS_PATH = ROOT / "results" / "tables" / "clustering_28_features" / "fixed_k_assignments.csv"
FIGURE_STEM = "Figure_5"

CLUSTERS = [1, 2, 3]
COLORS = {1: "#ffd92f", 2: "#66c2a5", 3: "#e78ac3"}
ARROW_COLORS = {1: "#8C6900", 2: "#246B53", 3: "#9D456F"}
NAMES = {1: "Tropics", 2: "Southern Temperate-Tropics", 3: "Temperate-Continental"}
INK = "#263746"
PANEL_LABEL_SIZE = 12
SHAPE_FEATURES = [
    ("amplitude", "Seasonal amplitude (SDs)"),
    ("trough_duration", "Trough duration (weeks/year)"),
    ("epidemic_duration", "Seasonal wave duration (weeks)"),
    ("onset_to_peak_duration_mean", "Onset-to-peak duration (weeks)"),
    ("peak_to_trough_duration_mean", "Peak-to-trough duration (weeks)"),
    ("ls_annual_power", "Annual periodogram power"),
]


def draw_maps():
    import os
    import sys
    sys.dont_write_bytecode = True
    os.environ.setdefault('MPLCONFIGDIR','/tmp/aim1_matplotlib')
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[name] = '1'
    from pathlib import Path
    import colorsys
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import rasterio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import to_rgb, LogNorm
    from matplotlib.cm import ScalarMappable
    import cartopy.crs as ccrs
    from sklearn.manifold import TSNE
    from calculate_features import KEYS
    from main_clustering import prepare, without_timing

    root = Path(__file__).resolve().parents[1]
    DATA = root / 'data/reference'
    PRIMARY = root / 'data/analysis_inputs/january_december/features.csv'
    SHIFTED = root / 'data/analysis_inputs/july_june/features.csv'
    FEATURES = pd.read_csv(DATA / 'feature_definitions.csv').feature.tolist()
    NO_TIMING = without_timing(FEATURES)
    OUT = root / 'results/figures'
    WORLD = gpd.read_file(DATA/'world_boundaries.gpkg')
    LOCATIONS = gpd.read_file(DATA/'location_boundaries.gpkg')
    PALETTE = ['#ffd92f','#e78ac3','#66c2a5']
    CLIMATE = {'Tropical':'#4c78a8','Dry':'#f58518','Temperate':'#54a24b','Continental':'#b279a2','Polar':'#b9b8b2'}
    CLASSES = ['Af','Am','Aw','BWh','BWk','BSh','BSk','Csa','Csb','Csc','Cwa','Cwb','Cwc','Cfa','Cfb','Cfc',
               'Dsa','Dsb','Dsc','Dsd','Dwa','Dwb','Dwc','Dwd','Dfa','Dfb','Dfc','Dfd','ET','EF']
    MAJORS = list(CLIMATE)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})


    def world_axes(ax):
        ax.set_extent([-180,180,-58,84],crs=ccrs.PlateCarree())
        ax.add_geometries(WORLD.geometry,ccrs.PlateCarree(),facecolor='white',edgecolor='#bbbbbb',linewidth=.3,zorder=0)
        for lat in (-23.5,0,23.5):
            ax.plot(np.linspace(-180,180,200),np.full(200,lat),transform=ccrs.PlateCarree(),lw=.5,ls='-' if lat == 0 else '--',color='#888888',zorder=5)
        ax.spines['geo'].set_visible(False)
        ax.set_facecolor('white')


    def location_shapes(frame):
        joined = LOCATIONS.merge(frame,on=KEYS,validate='one_to_one')
        joined['outline'] = joined.geometry.apply(lambda g:g.wkb_hex)
        return joined


    def aligned_colors(labels):
        slots = {2:{0:0,1:1},3:{}}
        used = set()
        overlaps = sorted([(int(sum((labels[3]==c)&(labels[2]==p))),c,p) for c in range(3) for p in range(2)],reverse=True)
        for n,c,p in overlaps:
            if n and c not in slots[3] and p not in used:
                slots[3][c]=p;used.add(p)
        for c in range(3):
            if c not in slots[3]:
                free=next(i for i in range(3) if i not in used)
                slots[3][c]=free;used.add(free)
        return slots


    def draw_cluster_map(ax, shapes, slots):
        world_axes(ax)
        for _, group in shapes.groupby('outline',sort=False):
            color = PALETTE[slots[int(group.cluster.iloc[0])]] if group.cluster.nunique()==1 else '#9a9a95'
            ax.add_geometries([group.geometry.iloc[0]],ccrs.PlateCarree(),facecolor=color,edgecolor='white',linewidth=.25,zorder=2)


    def cluster_figure(source, columns, number):
        frame = pd.read_csv(source).sort_values(KEYS).reset_index(drop=True)
        frame,x = prepare(frame,columns)
        embedding = TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',random_state=17).fit_transform(x)
        folder = {'3': 'clustering_28_features', 'S14': 'sensitivity_16_features', 'S16': 'sensitivity_year_shift'}[number]
        assignments = pd.read_csv(OUT.parent / 'tables' / folder / 'fixed_k_assignments.csv')
        aligned = frame[KEYS].merge(assignments, on=KEYS, validate='one_to_one', how='left')
        labels = {k: aligned[f'kmeans_k{k}'].to_numpy(int) - 1 for k in (2, 3)}
        slots = aligned_colors(labels)
        fig = plt.figure(figsize=(15,7),layout='constrained')
        grid = fig.add_gridspec(2,2,height_ratios=[2, 1])
        for j,k in enumerate((2,3)):
            ax = fig.add_subplot(grid[0,j],projection=ccrs.Robinson())
            draw_cluster_map(ax,location_shapes(frame.assign(cluster=labels[k])),slots[k])
            ax.set_title(f'{chr(65+j)}   k = {k}',loc='left',weight='bold')
            ax = fig.add_subplot(grid[1,j])
            ax.set_box_aspect(5 / 8)
            handles=[]
            for c in range(k):
                chosen=labels[k]==c;color=PALETTE[slots[k][c]]
                ax.scatter(embedding[chosen,0],embedding[chosen,1],s=19,c=color,edgecolors='#555555',linewidths=.3)
                handles.append(Patch(facecolor=color,label=f'Cluster {c+1} (n={sum(chosen)})'))
            ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.15),ncol=k,frameon=False,fontsize=8)
            ax.set(xlabel='t-SNE 1',ylabel='t-SNE 2')
            ax.spines[['top','right']].set_visible(False)
        fig.savefig(OUT/f'Figure_{number}.png',dpi=300,facecolor='white')
        plt.close(fig)


    def climate_figure():
        with rasterio.open(DATA/'koppen_classes.tif') as src:
            minor=src.read(1); transform=src.transform; bounds=src.bounds
        with rasterio.open(DATA/'population_counts.tif') as src:
            pop=src.read(1).astype(float)
        major=np.zeros(minor.shape,dtype=np.uint8)
        for code,label in enumerate(CLASSES,1):major[minor==code]=ord(label[0])-ord('A')+1
        lat=transform.f+(np.arange(minor.shape[0])+.5)*transform.e
        area=abs(transform.a*transform.e)*111.32**2*np.cos(np.deg2rad(lat))
        density=np.maximum(pop,0)/area[:,None]
        minor,major,density=minor[::2,::2],major[::2,::2],density[::2,::2]
        palette={}
        for name in MAJORS:
            codes=[i for i,label in enumerate(CLASSES,1) if label[0]=='ABCDE'[MAJORS.index(name)]]
            hue,light,sat=colorsys.rgb_to_hls(*to_rgb(CLIMATE[name]))
            for j,code in enumerate(codes):
                palette[code]=colorsys.hls_to_rgb(hue,float(np.linspace(.3,.78,len(codes))[j]),sat)
        rgb_minor=np.ones(minor.shape+(3,),dtype=np.float32)
        rgb_major=np.ones(minor.shape+(3,),dtype=np.float32)
        for code,color in palette.items():rgb_minor[minor==code]=color
        for i,name in enumerate(MAJORS,1):rgb_major[major==i]=np.array(to_rgb(CLIMATE[name]))*.8+.2
        shade=np.clip(np.log10(np.maximum(density,1))/np.log10(3000),0,1)*.88
        rgb_pop=rgb_major*(1-shade[...,None])+np.array([.04,.04,.04])*shade[...,None]
        rgb_pop[major==0]=1
        fig=plt.figure(figsize=(16,11),layout='constrained')
        grid=fig.add_gridspec(2,2)
        for i,(rgb,title) in enumerate([(rgb_minor,'A   Köppen-Geiger classes'),(rgb_major,'B   Major climate classes'),
                                        (rgb_pop,'C   Climate and population density'),(None,'D   Included locations')]):
            ax=fig.add_subplot(grid[i//2,i%2],projection=ccrs.Robinson())
            world_axes(ax);ax.set_title(title,loc='left',weight='bold')
            if rgb is not None:
                ax.imshow(rgb,origin='upper',extent=[bounds.left,bounds.right,bounds.bottom,bounds.top],transform=ccrs.PlateCarree(),regrid_shape=600,interpolation='nearest',zorder=1)
            else:
                frame=pd.read_csv(PRIMARY)
                shapes=location_shapes(frame)
                shapes=shapes.drop_duplicates('outline')
                shapes['area']=shapes.geometry.apply(lambda g:g.area)
                for r in shapes.sort_values('area',ascending=False).itertuples():
                    ax.add_geometries([r.geometry],ccrs.PlateCarree(),facecolor=np.array(to_rgb(CLIMATE[r.koppen_major]))*.8+.2,edgecolor='#555555',linewidth=.25,zorder=2)
            if i==0:
                handles=[Patch(facecolor=palette[c],label=label) for c,label in enumerate(CLASSES,1)]
                ax.legend(handles=handles,ncol=10,fontsize=6,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.01),columnspacing=.8,handlelength=1)
            else:
                names=MAJORS[:4] if i==3 else MAJORS
                ax.legend(handles=[Patch(facecolor=np.array(to_rgb(CLIMATE[n]))*.8+.2,label=n) for n in names],ncol=len(names),fontsize=7,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.01))
            if i==2:
                cb=fig.colorbar(ScalarMappable(norm=LogNorm(1,3000),cmap='Greys'),ax=ax,orientation='horizontal',fraction=.025,pad=.17,shrink=.6)
                cb.set_label('People per km² (log scale)')
        fig.savefig(OUT/'Figure_S1.png',dpi=300,facecolor='white')
        plt.close(fig)


    OUT.mkdir(parents=True,exist_ok=True)
    cluster_figure(PRIMARY,FEATURES,'3')
    cluster_figure(PRIMARY,NO_TIMING,'S14')
    cluster_figure(SHIFTED,FEATURES,'S16')
    climate_figure()


def week_angle(week):
    return 2 * np.pi * ((float(week) - 1) % 52) / 52


def circular_mct_summary(group):
    cosine = group["mct_cos"].to_numpy(dtype=float)
    sine = group["mct_sin"].to_numpy(dtype=float)
    weeks = np.mod(np.arctan2(sine, cosine), 2 * np.pi) / (2 * np.pi) * 52 + 1
    angles = (weeks - 1) / 52 * 2 * np.pi
    center = np.mod(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()), 2 * np.pi) / (2 * np.pi) * 52 + 1
    quartiles = np.percentile((weeks - center + 26) % 52, [25, 50, 75])
    q1, median, q3 = ((quartiles + center - 27) % 52) + 1
    return float(q1), float(median), float(q3)


def draw_rose(ax, group, cluster, n):
    color = COLORS[cluster]
    weeks = np.mod(np.arctan2(group.mct_sin, group.mct_cos), 2 * np.pi) / (2 * np.pi) * 52 + 1
    n_bins = 26
    edges = np.linspace(1, 53, n_bins + 1)
    counts, _ = np.histogram(weeks, bins=edges)
    proportions = counts / counts.sum()
    centers = (edges[:-1] + edges[1:]) / 2

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.bar(
        [week_angle(w) for w in centers], np.sqrt(proportions),
        width=2 * np.pi / n_bins * .94, color=color, alpha=.78,
        edgecolor="white", linewidth=.6, zorder=2,
    )
    q1, median, q3 = circular_mct_summary(group)
    regularity = float(group.mct_rbar.median())

    iqr_span = (q3 - q1) % 52
    arc_weeks = q1 + np.linspace(0, iqr_span, 240)
    ax.plot([week_angle(w) for w in arc_weeks], np.full(240, 1.075),
            color=color, lw=4.0, solid_capstyle="round", clip_on=False, zorder=6)
    median_angle = week_angle(median)
    ax.plot([median_angle, median_angle], [1.025, 1.125], color=INK, lw=2.2,
            solid_capstyle="butt", clip_on=False, zorder=8)
    ax.annotate(
        "", xy=(median_angle, regularity), xytext=(median_angle, 0),
        arrowprops={"arrowstyle": "-|>", "color": ARROW_COLORS[cluster], "lw": 3.5,
                    "mutation_scale": 21, "shrinkA": 0, "shrinkB": 0},
        zorder=7,
    )
    ax.set_ylim(0, 1.15)
    ax.set_xticks([week_angle(w) for w in [1, 14, 27, 40]], ["1", "14", "27", "40"], fontsize=10)
    ax.tick_params(axis="x", pad=3)
    ax.set_yticks([.25, .5, .75, 1.0], ["", "", "", ""])
    ax.set_rlabel_position(135)
    ax.grid(alpha=.22, linewidth=.8)
    ax.spines["polar"].set_color("#52616D")
    ax.spines["polar"].set_linewidth(.9)
    ax.set_title(NAMES[cluster], color="#263746", fontsize=12,
                 fontweight="semibold", pad=22)


def draw_cluster_mct_shape():
    features = pd.read_csv(ROOT / "data/analysis_inputs/january_december/features.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    assignments = pd.read_csv(ASSIGNMENTS_PATH)[["country", "location", "kmeans_k3"]]
    frame = features.merge(assignments, on=["country", "location"], how="inner", validate="one_to_one")
    frame = frame.rename(columns={"kmeans_k3": "cluster"})

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#52616D",
        "axes.labelcolor": "#263746",
        "xtick.color": "#263746",
        "ytick.color": "#263746",
        "axes.unicode_minus": False,
    })

    fig = plt.figure(figsize=(15, 19), layout="constrained")
    grid = fig.add_gridspec(5, 2, height_ratios=[.78, .18, 1, 1, 1])
    rose_grid = grid[0, :].subgridspec(1, 4, wspace=.03)
    rose_axes = [fig.add_subplot(rose_grid[0, i], projection="polar") for i in range(3)]
    fig.text(.018, .987, "A", ha="left", va="top", fontsize=PANEL_LABEL_SIZE,
             fontweight="bold", color=INK)

    counts = frame.cluster.value_counts().reindex(CLUSTERS)
    for ax, cluster in zip(rose_axes, CLUSTERS):
        group = frame.loc[frame.cluster.eq(cluster)]
        draw_rose(ax, group, cluster, int(counts[cluster]))

    rng = np.random.default_rng(17)
    x_positions = np.array([1.0, 1.5, 2.0])
    cluster_labels = ["Tropics", "S Temperate-Tropics", "Temperate-Continental"]
    for index, (feature, axis_label) in enumerate(SHAPE_FEATURES):
        row, col = divmod(index, 2)
        ax = fig.add_subplot(grid[row + 2, col])
        groups = [frame.loc[frame.cluster.eq(k), feature].dropna().to_numpy(dtype=float) for k in CLUSTERS]
        boxes = ax.boxplot(
            groups, positions=x_positions, widths=.25, patch_artist=True, showfliers=False,
            medianprops={"color": "#263746", "linewidth": 1.3},
            whiskerprops={"color": "#52616D", "linewidth": 1},
            capprops={"color": "#52616D", "linewidth": 1},
            boxprops={"edgecolor": "#52616D", "linewidth": .8},
        )
        for box, cluster in zip(boxes["boxes"], CLUSTERS):
            box.set_facecolor(COLORS[cluster])
            box.set_alpha(.52)
        for x, values, cluster in zip(x_positions, groups, CLUSTERS):
            jitter = rng.uniform(-.06, .06, len(values))
            ax.scatter(x + jitter, values, s=18, color=COLORS[cluster], alpha=.52,
                       edgecolors="white", linewidths=.25, zorder=3)
        ax.set_xticks(x_positions, cluster_labels, rotation=18, ha="right")
        ax.set_xlim(x_positions[0] - .18, x_positions[-1] + .18)
        ax.set_ylabel(axis_label)
        ax.set_title(chr(ord("B") + index), loc="left", weight="bold", color=INK,
                     fontsize=PANEL_LABEL_SIZE, pad=7)
        ax.grid(axis="y", color="#e8ecef", linewidth=.7)
        ax.set_axisbelow(True)

    png_path = OUT / f"{FIGURE_STEM}.png"
    with TemporaryDirectory(dir=OUT) as tmp:
        tmp = Path(tmp)
        fig.savefig(tmp / png_path.name, dpi=450, bbox_inches="tight", facecolor="white")
        (tmp / png_path.name).replace(png_path)
    plt.close(fig)


FIGURES = {
    'maps': draw_maps,
    'cluster-shape': draw_cluster_mct_shape,
}


def main():
    parser = argparse.ArgumentParser(description='Generate Aim 1 Figures 3, 5, S1, S14, and S16.\nUse --only maps to select the map group explicitly.\n')
    parser.add_argument('--only', choices=FIGURES, help='draw only one figure group')
    args = parser.parse_args()
    for name in (args.only,) if args.only else FIGURES:
        matplotlib.rcdefaults()
        FIGURES[name]()


if __name__ == '__main__':
    main()
