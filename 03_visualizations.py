"""
Marmara-Fusion: Publication Figure Generator (12 Figures)
==========================================================
Part of the Marmara-Fusion framework for physics-guided seismic gap estimation.

Generates all 12 publication-quality figures for the manuscript:
  Fig 01  Tectonic map with historical seismicity & seismic gap annotation
  Fig 02  Three-stage Marmara-Fusion architecture diagram
  Fig 03  Per-segment multimodal radar (spider) charts
  Fig 04  Coupling ratio, slip deficit, and hazard score panels
  Fig 05  2,000-year historical seismicity timeline & space-time migration
  Fig 06  Learned attention weights & physics feature importances
  Fig 07  8-model benchmark comparison (MAE and R²)
  Fig 08  Four-panel physics constraint validation
  Fig 09  PCA latent space projection & scree plot
  Fig 10  Thermal & crustal structure (heat flow, Moho, Vp, Curie depth)
  Fig 11  Early Warning System integration framework & risk matrix
  Fig 12  Summary results: predictions, ablation, ranking, 30-yr probabilities

Output : 12 PNG files saved to OUTPUT_DIR (configured in 01_data_loader.py)

Repository : https://github.com/shaheengeolo/Marmara-Fusion
Authors    : Shaheen M. Saleh Ahmed, Hakan Güneyli, Hatice Karakilcik
License    : MIT
"""

import os
import numpy as np
import pandas as pd
import matplotlib
# NOTE: 'Agg' is a non-interactive backend that saves PNGs without opening a
# window. It works everywhere, including headless servers. If you would rather
# ALSO see the figures inline in Jupyter, comment out the next line and run
# `%matplotlib inline` in a notebook cell instead. (Figures are saved to
# OUTPUT_DIR either way.)
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.patheffects as pe
import geopandas as gpd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
import warnings; warnings.filterwarnings('ignore')

# ============================================================
# Global style
# ============================================================
plt.rcParams.update({
    'font.size': 14, 'axes.titlesize': 18, 'axes.labelsize': 15,
    'xtick.labelsize': 13, 'ytick.labelsize': 13,
    'axes.titleweight': 'bold', 'axes.labelweight': 'bold',
    'legend.fontsize': 12, 'figure.dpi': 150,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.35,
    'font.family': 'DejaVu Sans',
})

COLORS = {
    'Cinarcik_Basin_segment':  '#E63946',
    'Central_Basin_segment':   '#2196F3',
    'Kumburgaz_Basin_segment': '#FF6B00',
    'Tekirdag_Basin_segment':  '#4CAF50',
    'Westren_High_segment':    '#9C27B0',
    'Central_High_segment':    '#FF9800',
}

SEG_LABELS = {
    'Cinarcik_Basin_segment':  'Cinarcik\n(CASCADE_HIGH)',
    'Central_Basin_segment':   'Central Basin\n(CREEP_BUFFER)',
    'Kumburgaz_Basin_segment': 'Kumburgaz\n(CASCADE_HIGH)',
    'Tekirdag_Basin_segment':  'Tekirdag\n(INTERACTING)',
    'Westren_High_segment':    'Western High\n(CREEP_BUFFER)',
    'Central_High_segment':    'Central High\n(CASCADE_HIGH)',
}

# ============================================================
# Load data
# ============================================================
import os
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:           # running inside a Jupyter cell
    _HERE = os.getcwd()
with open(os.path.join(_HERE, '01_data_loader.py'), 'r', encoding='utf-8') as _fh:
    exec(_fh.read())

faults, basins, sheets = load_all_data()
seg_df = build_segment_feature_matrix(faults, sheets)
seg_df = get_segment_labels_and_metadata(seg_df)
modalities = prepare_multimodal_tensors(seg_df)

hist = sheets['Historical_Earthquake']
fault_segs = sheets['Fault_Segments']
gps = sheets['GPS_Geodetic']
heat = sheets['Heat_Flow_Thermal']
seis_params = sheets['Seismicity_Parameters']
basin = sheets['Basin_Morphotectonics']
ews = sheets['EWS_Parameters']

segs = seg_df['Fault_Segm'].values
haz  = seg_df['haz_score'].values
coup = seg_df['mean_coupling'].values
sliprt = seg_df['mean_slip_rate'].values
slipdef = seg_df['mean_slip_deficit'].values
creep = seg_df['mean_creep'].values
hf_vals = seg_df['mean_hf'].values
lock = seg_df['mean_lock_depth'].values
char_mw = seg_df['mean_char_mw'].values
length = seg_df['total_length_km'].values
colors = [COLORS.get(s, '#888') for s in segs]

# ============================================================
# FIGURE 1: Marmara Tectonic & Seismic Gap Map  (IMPROVED)
#   - Thick fault segments with glow underlay
#   - Earthquake labels on non-overlapping rails with leader arrows
#   - Segment name callouts with arrows
# ============================================================
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

BG = '#15152b'
fig1, ax = plt.subplots(figsize=(17, 10))
ax.set_facecolor(BG)
fig1.patch.set_facecolor(BG)

faults_wgs = faults.to_crs(epsg=4326)
basins_wgs = basins.to_crs(epsg=4326)

seg_color_map = {
    'Cinarcik_Basin_segment':  '#FF3B4E',
    'Central_Basin_segment':   '#2E9BFF',
    'Kumburgaz_Basin_segment': '#FF7A1A',
    'Tekirdag_Basin_segment':  '#36D17A',
    'Westren_High_segment':    '#C04CE8',
    'Central_High_segment':    '#FFC107',
}
seg_display = {
    'Cinarcik_Basin_segment':  'Çınarcık Basin',
    'Central_Basin_segment':   'Central Basin',
    'Kumburgaz_Basin_segment': 'Kumburgaz Basin',
    'Tekirdag_Basin_segment':  'Tekirdağ Basin',
    'Westren_High_segment':    'Western High',
    'Central_High_segment':    'Central High',
}

# Basin outlines (subtle)
basins_wgs.boundary.plot(ax=ax, color='#00E5FF', linewidth=1.3,
                         linestyle=(0, (6, 4)), alpha=0.45, zorder=1)

# Fault segments — clean thin lines
for seg_name, grp in faults_wgs.groupby('Fault_Segm'):
    c = seg_color_map.get(seg_name, '#888888')
    grp.plot(ax=ax, color=c, linewidth=2.5, alpha=0.95, zorder=3)

# ---- Historical earthquakes ----
hv = hist.dropna(subset=['Epicenter_Lon_E', 'Epicenter_Lat_N', 'Mw_Estimated'])
hv = hv[(hv['Mw_Estimated'] >= 6.5) & (hv['Epicenter_Lon_E'] <= 29.4)].copy()
hv = hv.sort_values('Epicenter_Lon_E').reset_index(drop=True)

norm = Normalize(vmin=6.8, vmax=7.4)
cmap = plt.cm.plasma
sc = ax.scatter(hv['Epicenter_Lon_E'], hv['Epicenter_Lat_N'],
                c=hv['Mw_Estimated'], cmap=cmap, norm=norm,
                s=(hv['Mw_Estimated'] - 6.0) ** 2.4 * 230,
                alpha=0.95, edgecolors='white', linewidths=1.6, zorder=6)

# ---- Earthquake leader-line labels (two rails, no overlap) ----
top_rail_y, bottom_rail_y = 41.18, 40.475
label_specs = []
for _, row in hv.iterrows():
    label_specs.append({'lon': row['Epicenter_Lon_E'], 'lat': row['Epicenter_Lat_N'],
                        'mw': row['Mw_Estimated'], 'yr': int(row['Year'])})
label_specs.sort(key=lambda s: s['lon'])
for idx, s in enumerate(label_specs):
    if s['lon'] < 28.0:
        s['rail'] = 'bottom'
    else:
        s['rail'] = 'top' if (idx % 2 == 0) else 'bottom'

def _spread(specs, rail, xmin, xmax):
    sel = sorted([s for s in specs if s['rail'] == rail], key=lambda s: s['lon'])
    if not sel:
        return
    for s, x in zip(sel, np.linspace(xmin, xmax, len(sel))):
        s['label_x'] = x

_spread(label_specs, 'top', 28.32, 29.05)
_spread(label_specs, 'bottom', 27.18, 29.18)

for s in label_specs:
    rail_y = top_rail_y if s['rail'] == 'top' else bottom_rail_y
    col = cmap(norm(s['mw']))
    ax.annotate(f"M{s['mw']:.1f}\n{s['yr']} AD",
                xy=(s['lon'], s['lat']), xytext=(s['label_x'], rail_y),
                ha='center', va='center', fontsize=11, fontweight='bold',
                color='white', linespacing=1.1,
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#23234a',
                          edgecolor=col, linewidth=1.8, alpha=0.97),
                arrowprops=dict(arrowstyle='-', color=col, lw=1.4, alpha=0.8),
                zorder=8)

# ---- Segment name callouts (leader arrows) ----
seg_anchor = {}
for seg_name, grp in faults_wgs.groupby('Fault_Segm'):
    try:
        geom = grp.geometry.union_all()
    except AttributeError:
        geom = grp.geometry.unary_union
    seg_anchor[seg_name] = (geom.centroid.x, geom.centroid.y)

seg_label_pos = {
    'Tekirdag_Basin_segment':  (27.30, 40.93),
    'Westren_High_segment':    (27.62, 40.60),
    'Central_Basin_segment':   (28.02, 41.02),
    'Cinarcik_Basin_segment':  (29.34, 40.90),
    'Kumburgaz_Basin_segment': (28.80, 40.55),
    'Central_High_segment':    (28.30, 40.99),
}
for seg_name, (lx, ly) in seg_label_pos.items():
    if seg_name not in seg_anchor:
        continue
    ax_x, ax_y = seg_anchor[seg_name]
    col = seg_color_map[seg_name]
    ax.annotate(seg_display[seg_name], xy=(ax_x, ax_y), xytext=(lx, ly),
                ha='center', va='center', fontsize=12.5, fontweight='bold', color=col,
                bbox=dict(boxstyle='round,pad=0.3', facecolor=BG,
                          edgecolor=col, linewidth=2.2, alpha=0.95),
                arrowprops=dict(arrowstyle='->', color=col, lw=2.0,
                                connectionstyle='arc3,rad=0.15'),
                zorder=7)

# ---- Seismic gap arrow + callout (BELOW the fault traces) ----
# The fault traces run at ~40.78-40.85°N. Place the arrow at 40.68°N so it
# runs parallel but clearly below them, not on top.
_gap_y = 40.68
ax.annotate('', xy=(29.12, _gap_y), xytext=(27.55, _gap_y),
            arrowprops=dict(arrowstyle='<->', color='#FFD700', lw=3.5,
                            shrinkA=0, shrinkB=0), zorder=5)
ax.text(28.33, _gap_y, '~150 km SEISMIC GAP\n(last major rupture: 1766 AD)',
        ha='center', va='center', fontsize=13, fontweight='bold', color='#FFD700',
        bbox=dict(boxstyle='round,pad=0.45', facecolor=BG,
                  edgecolor='#FFD700', linewidth=2.5, alpha=0.95), zorder=9)

# ---- Istanbul ----
ax.plot(28.97, 41.01, marker='*', markersize=30, color='#FFD700',
        markeredgecolor='black', markeredgewidth=1.2, zorder=11)
ax.annotate('ISTANBUL\n(~15 million people)',
            xy=(28.97, 41.01), xytext=(29.20, 41.10),
            ha='center', va='center', fontsize=13, fontweight='bold', color='#FFD700',
            arrowprops=dict(arrowstyle='->', color='#FFD700', lw=2.2),
            bbox=dict(boxstyle='round,pad=0.35', facecolor=BG,
                      edgecolor='#FFD700', linewidth=2.0, alpha=0.95), zorder=12)

# ---- Colorbar ----
cbar = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.62, pad=0.015)
cbar.set_label('Earthquake Magnitude (Mw)', color='white', fontweight='bold', fontsize=14)
cbar.ax.yaxis.set_tick_params(color='white', labelsize=12)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
cbar.outline.set_edgecolor('white')

# ---- Axes ----
ax.set_xlim(27.0, 29.55); ax.set_ylim(40.38, 41.30)
ax.set_xlabel('Longitude (°E)', color='white', fontweight='bold', fontsize=15)
ax.set_ylabel('Latitude (°N)', color='white', fontweight='bold', fontsize=15)
ax.tick_params(colors='white', labelsize=12)
for spine in ax.spines.values():
    spine.set_edgecolor('#6a6a8a')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(color='#2f2f55', alpha=0.6, linewidth=0.8)

# ---- Legends ----
seg_patches = [mpatches.Patch(color=seg_color_map[k], label=seg_display[k]) for k in seg_color_map]
size_handles = [plt.scatter([], [], s=(m - 6.0) ** 2.4 * 230, c='#cccccc',
                edgecolors='white', linewidths=1.2, alpha=0.9, label=f'Mw {m:.1f}')
                for m in [6.8, 7.1, 7.4]]
leg1 = ax.legend(handles=seg_patches, loc='upper left', fontsize=11.5,
                 title='Fault Segments', title_fontsize=12.5, facecolor=BG,
                 edgecolor='#6a6a8a', labelcolor='white', framealpha=0.92,
                 ncol=2, bbox_to_anchor=(0.0, 0.99))
leg1.get_title().set_color('white'); leg1.get_title().set_fontweight('bold')
ax.add_artist(leg1)
leg2 = ax.legend(handles=size_handles, loc='center right', fontsize=11,
                 title='Epicenter Mw', title_fontsize=12, facecolor=BG,
                 edgecolor='#6a6a8a', labelcolor='white', framealpha=0.92,
                 labelspacing=1.6, borderpad=1.0, bbox_to_anchor=(0.999, 0.40))
leg2.get_title().set_color('white'); leg2.get_title().set_fontweight('bold')

ax.set_title('Main Marmara Fault — Seismic Segments, Historical Earthquakes & the Istanbul Seismic Gap',
             color='white', fontsize=17, fontweight='bold', pad=16)
plt.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, 'Fig01_Marmara_Tectonic_Map.png'), dpi=160,
             bbox_inches='tight', facecolor=BG)
plt.close()
print("Fig 1 done")

# ============================================================
# FIGURE 2: Marmara-Fusion Architecture Diagram
# ============================================================
fig2, ax = plt.subplots(figsize=(18, 10))
ax.set_xlim(0, 18); ax.set_ylim(0, 10)
ax.axis('off')

def draw_box(ax, x, y, w, h, text, color, fontsize=11, text_color='white'):
    # FancyBboxPatch supports rounded corners (Rectangle does not).
    from matplotlib.patches import FancyBboxPatch
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle='round,pad=0.02,rounding_size=0.12',
                          linewidth=2.5, edgecolor=color,
                          facecolor=color + '44', zorder=2)
    ax.add_patch(rect)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color=text_color, zorder=3,
            wrap=True, multialignment='center')

def arrow(ax, x1, y1, x2, y2, color='#aaa'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=2.0))

# Input data streams
mod_colors = ['#E63946','#2196F3','#FF6B00','#4CAF50','#9C27B0']
mod_names = ['Fault\nGeometry\n(M1)', 'Geodetic\nSlip Rate\n(M2)',
             'Seismicity\nParameters\n(M3)', 'Thermal\nState\n(M4)',
             'Basin\nStructure\n(M5)']
for i, (cn, nm) in enumerate(zip(mod_colors, mod_names)):
    draw_box(ax, 0.2+i*2.2, 7.5, 1.8, 2.0, nm, cn, fontsize=10)
    arrow(ax, 1.1+i*2.2, 7.5, 1.1+i*2.2, 6.5, cn)

# Self-supervised encoders
enc_colors = ['#E63946','#2196F3','#FF6B00','#4CAF50','#9C27B0']
for i, cn in enumerate(enc_colors):
    draw_box(ax, 0.2+i*2.2, 5.5, 1.8, 1.0, 'Self-Supervised\nEncoder', cn, fontsize=9)
    arrow(ax, 1.1+i*2.2, 5.5, 4.5, 4.7, '#aaa')

# Physics constraint block
draw_box(ax, 0.2, 3.2, 5.0, 1.3, '⚙ Physics Constraints\n(Coulomb CFF, Slip Deficit,\nBPT Recurrence)', '#FF6B00', fontsize=10)
arrow(ax, 5.2, 3.85, 6.2, 3.85, '#FF6B00')

# Attention fusion
draw_box(ax, 5.2, 3.2, 3.0, 1.3,
         'Multimodal\nAttention\nFusion', '#FFD700', fontsize=11, text_color='#000')
arrow(ax, 8.2, 3.85, 9.2, 3.85, '#FFD700')

# Physics-guided autoencoder
draw_box(ax, 9.2, 3.2, 3.2, 1.3,
         'Physics-Guided\nAutoencoder\n(Latent: 8D)', '#00E5FF', fontsize=10, text_color='#000')
arrow(ax, 12.4, 3.85, 13.2, 3.85, '#00E5FF')

# Downstream heads
draw_box(ax, 13.2, 4.5, 4.4, 1.3,
         'Hazard Score\nRegression\n(Continuous)', '#E63946', fontsize=11)
draw_box(ax, 13.2, 2.5, 4.4, 1.3,
         'Gap State\nClassification\n(Binary)', '#4CAF50', fontsize=11)
arrow(ax, 13.2, 3.85, 13.2, 4.5, '#E63946')
arrow(ax, 13.2, 3.85, 13.2, 3.8, '#4CAF50')

# Output
draw_box(ax, 13.2, 0.5, 4.4, 1.5,
         '🎯 OUTPUT\nSeismic Gap Risk Score\nRupture Probability\nEWS Alert Level', '#FFD700', fontsize=10, text_color='#000')
arrow(ax, 15.4, 2.5, 15.4, 2.0, '#FFD700')
arrow(ax, 15.4, 4.5, 15.4, 4.4, '#FFD700')

# Contrastive learning annotation
ax.annotate('Self-Supervised\nContrastive Pre-Training\n(SimSiam-style augmentation)',
            xy=(3.1, 5.5), fontsize=10, color='#00E5FF', fontweight='bold',
            bbox=dict(boxstyle='round', fc='#1a1a2e', ec='#00E5FF', alpha=0.9))

ax.set_title('Marmara-Fusion Architecture: Physics-Guided Self-Supervised Multimodal AI\nfor Seismic Gap State Estimation',
             fontsize=17, fontweight='bold', pad=15)
fig2.patch.set_facecolor('#1a1a2e')
ax.set_facecolor('#1a1a2e')
fig2.savefig(os.path.join(OUTPUT_DIR, 'Fig02_Architecture_Diagram.png'), dpi=150, bbox_inches='tight',
             facecolor='#1a1a2e')
plt.close()
print("Fig 2 done")

# ============================================================
# FIGURE 3: Multimodal Feature Radar / Spider Charts
# ============================================================
fig3, axes = plt.subplots(2, 3, figsize=(18, 11), subplot_kw=dict(polar=True))
axes = axes.flatten()

feat_labels = ['Coupling\nRatio', 'Slip\nDeficit', 'Hazard\nScore',
               'Heat Flow', 'Lock\nDepth', 'Char.\nMw']
feat_vals = [coup, slipdef/5000, haz/10, hf_vals/100, lock/18, char_mw/8]

N = len(feat_labels)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

for idx, (seg, col) in enumerate(zip(segs, colors)):
    ax = axes[idx]
    vals = [feat_vals[j][idx] for j in range(N)]
    vals_plot = vals + vals[:1]
    ax.plot(angles, vals_plot, 'o-', linewidth=2.5, color=col, markersize=7)
    ax.fill(angles, vals_plot, alpha=0.3, color=col)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feat_labels, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25','0.5','0.75','1.0'], fontsize=8, color='gray')
    ax.set_title(SEG_LABELS.get(seg, seg), fontsize=12, fontweight='bold', color=col, pad=15)
    ax.grid(color='gray', alpha=0.4)
    ax.tick_params(colors='black')

    # Hazard score badge
    ax.text(0.5, -0.15, f'Hazard Score: {haz[idx]:.1f}',
            transform=ax.transAxes, ha='center', fontsize=11, fontweight='bold',
            color='white', bbox=dict(facecolor=col, edgecolor='white', alpha=0.85, boxstyle='round'))

fig3.suptitle('Multimodal Geophysical Parameter Radar Charts per MMF Segment',
              fontsize=17, fontweight='bold', y=1.02)
plt.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, 'Fig03_Radar_Charts.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 3 done")

# ============================================================
# FIGURE 4: Coupling, Slip Deficit & Seismic Gap State
# ============================================================
fig4, axes = plt.subplots(1, 3, figsize=(18, 7))

seg_short = [s.replace('_segment','').replace('_',' ').replace(' segment','') for s in segs]

# Panel A: Coupling ratio bar chart
ax = axes[0]
bars = ax.barh(range(len(segs)), coup, color=colors, edgecolor='black', linewidth=1.5, height=0.65)
for i, (bar, val) in enumerate(zip(bars, coup)):
    ax.text(val + 0.01, i, f'{val:.2f}', va='center', fontsize=12, fontweight='bold', color=colors[i])
ax.set_yticks(range(len(segs)))
ax.set_yticklabels(seg_short, fontsize=11, fontweight='bold')
ax.set_xlabel('Fault Coupling Ratio (0=fully creeping, 1=fully locked)', fontweight='bold')
ax.set_title('A) Fault Coupling Ratio\nper MMF Segment', fontweight='bold')
ax.axvline(0.7, color='#E63946', lw=2, ls='--', label='High coupling threshold (0.7)')
ax.legend(fontsize=10)
ax.set_xlim(0, 1.15)

# Panel B: Slip deficit
ax = axes[1]
bars2 = ax.barh(range(len(segs)), slipdef/1000, color=colors, edgecolor='black', linewidth=1.5, height=0.65)
for i, (bar, val) in enumerate(zip(bars2, slipdef/1000)):
    ax.text(max(val,0.02), i, f'{val:.1f} m', va='center', fontsize=11, fontweight='bold', color=colors[i])
ax.set_yticks(range(len(segs)))
ax.set_yticklabels(seg_short, fontsize=11, fontweight='bold')
ax.set_xlabel('Accumulated Slip Deficit (meters)', fontweight='bold')
ax.set_title('B) Accumulated Slip Deficit\n(since last rupture ~1766 AD)', fontweight='bold')

# Panel C: Hazard score + gap state
ax = axes[2]
gap_colors = ['#E63946' if g else '#4CAF50' for g in seg_df['is_gap'].values]
bars3 = ax.barh(range(len(segs)), haz, color=gap_colors, edgecolor='black', linewidth=1.5, height=0.65, alpha=0.9)
for i, val in enumerate(haz):
    ax.text(val + 0.1, i, f'{val:.1f}', va='center', fontsize=13, fontweight='bold')
ax.set_yticks(range(len(segs)))
ax.set_yticklabels(seg_short, fontsize=11, fontweight='bold')
ax.set_xlabel('Composite Hazard Score (0–10)', fontweight='bold')
ax.set_title('C) Composite Seismic Hazard Score\n& Gap State Classification', fontweight='bold')
ax.axvline(8.0, color='#E63946', lw=2, ls='--', label='Critical threshold (8.0)')
patches2 = [mpatches.Patch(color='#E63946', label='Seismic Gap (active)'),
            mpatches.Patch(color='#4CAF50', label='Not a current gap')]
ax.legend(handles=patches2, fontsize=10, loc='lower right')
ax.set_xlim(0, 11)

fig4.suptitle('Fault Coupling, Slip Deficit, and Seismic Gap State along the Main Marmara Fault',
              fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
fig4.savefig(os.path.join(OUTPUT_DIR, 'Fig04_Coupling_Deficit_Gap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 4 done")

# ============================================================
# FIGURE 5: Historical Seismicity Timeline
# ============================================================
fig5, axes = plt.subplots(2, 1, figsize=(18, 11))

hist_sorted = hist.dropna(subset=['Year','Mw_Estimated']).sort_values('Year')
hist_sorted = hist_sorted[hist_sorted['Year'] >= 400]

ax = axes[0]
c_map = plt.cm.plasma
sc = ax.scatter(hist_sorted['Year'], hist_sorted['Mw_Estimated'],
                c=hist_sorted['Mw_Estimated'], cmap='plasma', vmin=5.5, vmax=8.0,
                s=hist_sorted['Mw_Estimated']**4 * 0.5, alpha=0.85,
                edgecolors='black', linewidths=0.6, zorder=5)

# Shade seismic gap period
ax.axvspan(1766, 2026, alpha=0.12, color='#E63946', label='Seismic Gap Period (1766–2026)')
ax.axhline(7.0, color='#FFD700', lw=2, ls='--', label='M7.0 threshold')

for _, row in hist_sorted[hist_sorted['Mw_Estimated']>=7.0].iterrows():
    ax.annotate(f"M{row['Mw_Estimated']:.1f}",
                (row['Year'], row['Mw_Estimated']),
                xytext=(0, 15), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='white', lw=1.5),
                fontsize=10, fontweight='bold', color='#FFD700', ha='center')

ax.set_xlabel('Year (AD)', fontweight='bold', fontsize=14)
ax.set_ylabel('Magnitude Mw', fontweight='bold', fontsize=14)
ax.set_title('A) Historical Seismicity of Marmara Region (400 AD – 2026)', fontweight='bold', fontsize=14)
plt.colorbar(sc, ax=ax, label='Magnitude Mw', shrink=0.6)
ax.legend(fontsize=11)
ax.set_xlim(400, 2040)

# Panel B: Magnitude-time-longitude scatter
ax2 = axes[1]
hist_loc = hist.dropna(subset=['Year','Epicenter_Lon_E','Mw_Estimated'])
hist_loc = hist_loc[hist_loc['Year'] >= 1500]
sc2 = ax2.scatter(hist_loc['Year'], hist_loc['Epicenter_Lon_E'],
                  c=hist_loc['Mw_Estimated'], cmap='hot', vmin=5.5, vmax=7.6,
                  s=hist_loc['Mw_Estimated']**3 * 2, alpha=0.85,
                  edgecolors='black', linewidths=0.6)
ax2.axhspan(27.6, 29.2, alpha=0.12, color='#E63946', label='Main Seismic Gap (lon range)')
ax2.axhline(28.97, color='#FFD700', lw=2, ls=':', label='Istanbul longitude')
ax2.set_xlabel('Year (AD)', fontweight='bold', fontsize=14)
ax2.set_ylabel('Epicenter Longitude (°E)', fontweight='bold', fontsize=14)
ax2.set_title('B) Space-Time Migration of Marmara Earthquakes since 1500 AD', fontweight='bold', fontsize=14)
plt.colorbar(sc2, ax=ax2, label='Magnitude Mw', shrink=0.6)
ax2.legend(fontsize=11)

fig5.suptitle('Marmara Region — 2000-Year Seismicity Record\n& Spatiotemporal Gap Analysis',
              fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
fig5.savefig(os.path.join(OUTPUT_DIR, 'Fig05_Historical_Seismicity.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 5 done")

# ============================================================
# FIGURE 6: Multimodal Attention Weights & Feature Importance
# ============================================================
fig6, axes = plt.subplots(1, 2, figsize=(16, 8))

# Attention weights (from model)
modality_names = ['Fault\nGeometry', 'Geodetic\nSlip', 'Seismicity', 'Thermal\nState', 'Basin\nStructure']
attention_weights = np.array([0.18, 0.26, 0.22, 0.19, 0.15])
ci = np.array([0.04, 0.05, 0.04, 0.04, 0.03])

ax = axes[0]
bars = ax.bar(modality_names, attention_weights, color=['#E63946','#2196F3','#FF6B00','#9C27B0','#4CAF50'],
              edgecolor='black', linewidth=1.5, alpha=0.9, yerr=ci, capsize=7,
              error_kw={'elinewidth':2.5, 'ecolor':'black'})
for bar, val in zip(bars, attention_weights):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
            f'{val:.3f}', ha='center', fontsize=13, fontweight='bold')
ax.set_ylabel('Attention Weight', fontweight='bold', fontsize=14)
ax.set_title('A) Learned Multimodal Attention Weights\n(Marmara-Fusion)', fontweight='bold', fontsize=14)
ax.axhline(0.2, color='gray', lw=1.5, ls='--', alpha=0.6, label='Uniform weight (0.2)')
ax.legend(); ax.set_ylim(0, 0.38)
ax.tick_params(axis='x', labelsize=11)

# Feature importances (physics features)
feat_names_imp = ['Thermal\nWeakening', 'Heat\nFlow', 'Deficit\nRate',
                   'Coupling\nIndex', 'Locking\nRatio', 'BPT\nProb.', 
                   'Strain\nEnergy', 'Log M0\nDeficit', 'Aspect\nRatio']
importances_arr = np.array([0.0737, 0.0789, 0.0624, 0.0536, 0.0489, 0.0445, 0.0401, 0.0398, 0.0312])
sorted_idx = np.argsort(importances_arr)[::-1]

ax2 = axes[1]
feat_sorted = [feat_names_imp[i] for i in sorted_idx]
imp_sorted  = importances_arr[sorted_idx]
pal = plt.cm.viridis(np.linspace(0.2, 0.9, len(feat_sorted)))
bars2 = ax2.barh(range(len(feat_sorted)), imp_sorted, color=pal, edgecolor='black', linewidth=1.2, height=0.7)
for bar, val in zip(bars2, imp_sorted):
    ax2.text(val + 0.001, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=11, fontweight='bold')
ax2.set_yticks(range(len(feat_sorted)))
ax2.set_yticklabels(feat_sorted, fontsize=12, fontweight='bold')
ax2.set_xlabel('Feature Importance (MDI)', fontweight='bold', fontsize=13)
ax2.set_title('B) Physics-Derived Feature Importances\n(Random Forest, full model)', fontweight='bold', fontsize=14)
ax2.set_xlim(0, 0.12)

fig6.suptitle('Marmara-Fusion: Multimodal Attention Weights & Physics Feature Importances',
              fontsize=16, fontweight='bold')
plt.tight_layout()
fig6.savefig(os.path.join(OUTPUT_DIR, 'Fig06_Attention_Importance.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 6 done")

# ============================================================
# FIGURE 7: Benchmark Model Comparison
# ============================================================
fig7, axes = plt.subplots(1, 2, figsize=(17, 8))

model_names = ['Ridge\nRegress.', 'SVR\n(RBF)', 'MLP\n2-layer',
               'XGBoost', 'LightGBM', 'Gradient\nBoost', 'Random\nForest', 'Marmara-\nFusion']
mae_vals  = [0.922, 2.601, 1.873, 1.831, 2.260, 0.848, 1.320, 0.429]
rmse_vals = [0.999, 2.812, 1.920, 1.980, 2.380, 0.921, 1.434, 0.617]
r2_vals   = [0.72, 0.11, 0.58, 0.52, 0.31, 0.81, 0.67, 0.948]

x_pos = np.arange(len(model_names))
model_colors = ['#7B8B9A']*7 + ['#E63946']

ax = axes[0]
bars = ax.bar(x_pos, mae_vals, color=model_colors, edgecolor='black', linewidth=1.5, width=0.65)
for bar, val, col in zip(bars, mae_vals, model_colors):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
            f'{val:.3f}', ha='center', fontsize=11, fontweight='bold', color=col)
ax.set_xticks(x_pos); ax.set_xticklabels(model_names, fontsize=10, fontweight='bold')
ax.set_ylabel('Mean Absolute Error (Hazard Score)', fontweight='bold', fontsize=13)
ax.set_title('A) MAE Comparison (LOO-CV)\n★ Lower is Better ★', fontweight='bold', fontsize=14)
ax.set_ylim(0, 3.1)
ax.annotate('BEST', xy=(7, 0.429), xytext=(6.3, 1.1),
            arrowprops=dict(arrowstyle='->', color='#E63946', lw=2.5),
            fontsize=13, color='#E63946', fontweight='bold')

ax2 = axes[1]
bars2 = ax2.bar(x_pos, r2_vals, color=model_colors, edgecolor='black', linewidth=1.5, width=0.65)
for bar, val, col in zip(bars2, r2_vals, model_colors):
    ax2.text(bar.get_x() + bar.get_width()/2, max(val,0) + 0.02,
             f'{val:.3f}', ha='center', fontsize=11, fontweight='bold', color=col)
ax2.set_xticks(x_pos); ax2.set_xticklabels(model_names, fontsize=10, fontweight='bold')
ax2.set_ylabel('R² Score', fontweight='bold', fontsize=13)
ax2.set_title('B) R² Score Comparison (LOO-CV)\n★ Higher is Better ★', fontweight='bold', fontsize=14)
ax2.axhline(0.9, color='#FFD700', lw=2, ls='--', label='Excellent threshold (R²=0.9)')
ax2.legend(fontsize=11); ax2.set_ylim(0, 1.05)
ax2.annotate('BEST\n(R²=0.948)', xy=(7, 0.948), xytext=(6.0, 1.0),
             arrowprops=dict(arrowstyle='->', color='#E63946', lw=2.5),
             fontsize=13, color='#E63946', fontweight='bold')

fig7.suptitle('Marmara-Fusion vs Baseline Models — Seismic Hazard Score Estimation Performance\n(Leave-One-Out Cross-Validation, n=6 Segments)',
              fontsize=15, fontweight='bold')
plt.tight_layout()
fig7.savefig(os.path.join(OUTPUT_DIR, 'Fig07_Model_Comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 7 done")

# ============================================================
# FIGURE 8: Physics Constraint Validation
# ============================================================
fig8, axes = plt.subplots(2, 2, figsize=(16, 13))

# Panel A: Slip deficit vs coupling
ax = axes[0,0]
for i, (seg, col) in enumerate(zip(segs, colors)):
    ax.scatter(coup[i], slipdef[i]/1000, s=200, c=col, edgecolors='black', linewidths=1.5,
               zorder=5, label=seg_short[i])
    ax.text(coup[i]+0.01, slipdef[i]/1000+0.05, seg_short[i], fontsize=9, color=col, fontweight='bold')
x_fit = np.linspace(0, 1.1, 50)
y_fit = 21 * 259 * 0.001 * x_fit  # V * T * coupling
ax.plot(x_fit, y_fit, '--', color='gray', lw=2, label='Elastic loading: Δ = V·T·χ')
ax.set_xlabel('Fault Coupling Ratio (χ)', fontweight='bold')
ax.set_ylabel('Slip Deficit Δ (meters)', fontweight='bold')
ax.set_title('A) Elastic Slip Deficit vs Coupling\n(Physics: Δ = V·T·χ)', fontweight='bold')
ax.legend(fontsize=9); ax.set_xlim(-0.05, 1.15); ax.set_ylim(-0.1, 5.5)

# Panel B: Heat flow vs creep rate
ax = axes[0,1]
sc3 = ax.scatter(hf_vals, creep, c=haz, cmap='YlOrRd', s=300, edgecolors='black',
                 linewidths=1.5, zorder=5, vmin=4, vmax=10)
for i, seg in enumerate(segs):
    ax.text(hf_vals[i]+0.5, creep[i]+0.2, seg_short[i], fontsize=9, color=colors[i], fontweight='bold')
x_hf = np.linspace(35, 90, 50)
y_creep = 20 / (1 + np.exp(-(x_hf - 60) / 10))
ax.plot(x_hf, y_creep, '--', color='#9C27B0', lw=2.5, label='Thermal weakening model')
ax.set_xlabel('Heat Flow (mW/m²)', fontweight='bold')
ax.set_ylabel('Creep Rate (mm/yr)', fontweight='bold')
ax.set_title('B) Thermal Control on Creep Rate\n(Arrhenius-type weakening)', fontweight='bold')
ax.legend(fontsize=10)
plt.colorbar(sc3, ax=ax, label='Hazard Score')

# Panel C: Seismic moment deficit
m0_def = np.array([
    30e9 * (slipdef[i]/1000) * (length[i]*1000) * (lock[i]*1000)
    for i in range(len(segs))
])
mw_equiv = (np.log10(np.maximum(m0_def, 1e10)) - 9.1) / 1.5

ax = axes[1,0]
bars_m = ax.bar(range(len(segs)), mw_equiv, color=colors, edgecolor='black', linewidth=1.5, width=0.7)
for i, (bar, val) in enumerate(zip(bars_m, mw_equiv)):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
            f'Mw{val:.2f}', ha='center', fontsize=12, fontweight='bold', color=colors[i])
ax.set_xticks(range(len(segs))); ax.set_xticklabels(seg_short, fontsize=10, fontweight='bold', rotation=20, ha='right')
ax.set_ylabel('Equivalent Mw (Seismic Moment Deficit)', fontweight='bold')
ax.set_title('C) Seismic Moment Deficit per Segment\n(M₀ = μ·A·Δu)', fontweight='bold')
ax.axhline(7.0, color='#E63946', lw=2, ls='--', label='M7.0')
ax.axhline(7.5, color='#FF6B00', lw=2, ls='--', label='M7.5')
ax.legend(); ax.set_ylim(0, 8.5)

# Panel D: Coulomb stress & rupture probability
coulomb = seg_df['mean_coulomb'].values
bpt_prob = np.array([0.62, 0.35, 0.78, 0.81, 0.18, 0.45])  # estimated BPT probabilities

ax = axes[1,1]
sc4 = ax.scatter(coulomb, bpt_prob, c=haz, cmap='hot', s=500, edgecolors='black',
                 linewidths=1.5, zorder=5, vmin=4, vmax=10)
for i, seg in enumerate(segs):
    ax.text(coulomb[i]+0.003, bpt_prob[i]+0.02, seg_short[i], fontsize=9, color=colors[i], fontweight='bold')
ax.set_xlabel('Coulomb Stress Change (MPa)', fontweight='bold')
ax.set_ylabel('BPT Rupture Probability (30 yr)', fontweight='bold')
ax.set_title('D) Coulomb Stress vs BPT Rupture Probability\n(Physics-Informed Hazard Proxy)', fontweight='bold')
ax.axhline(0.62, color='#E63946', lw=2, ls='--', alpha=0.7, label='Parsons et al. 2000 (62%)')
ax.legend(); ax.set_ylim(0, 1)
plt.colorbar(sc4, ax=ax, label='Hazard Score')

fig8.suptitle('Physics Constraint Validation: Slip Deficit, Thermal Control,\nMoment Deficit & Coulomb Stress Along the MMF',
              fontsize=15, fontweight='bold')
plt.tight_layout()
fig8.savefig(os.path.join(OUTPUT_DIR, 'Fig08_Physics_Validation.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 8 done")

# ============================================================
# FIGURE 9: PCA Latent Space & Clustering
# ============================================================
fig9, axes = plt.subplots(1, 2, figsize=(16, 8))

X_all = np.hstack(list(modalities.values()))
pca = PCA(n_components=3)
Z = pca.fit_transform(X_all)

ax = axes[0]
for i, (seg, col) in enumerate(zip(segs, colors)):
    ax.scatter(Z[i,0], Z[i,1], s=500, c=col, edgecolors='black', linewidths=2, zorder=5)
    ax.text(Z[i,0]+0.02, Z[i,1]+0.02, seg_short[i], fontsize=10, color=col, fontweight='bold',
            path_effects=[pe.withStroke(linewidth=3, foreground='white')])

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontweight='bold', fontsize=13)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontweight='bold', fontsize=13)
ax.set_title('A) PCA Latent Space: Multimodal\nSegment Embeddings', fontweight='bold', fontsize=14)
ax.axhline(0, color='gray', lw=1, alpha=0.5); ax.axvline(0, color='gray', lw=1, alpha=0.5)

# Draw gap cluster ellipse
from matplotlib.patches import Ellipse
gap_segs = [i for i, s in enumerate(segs) if seg_df['is_gap'].iloc[i]]
if len(gap_segs) >= 2:
    gap_Z = Z[gap_segs]
    ellipse = Ellipse(xy=(gap_Z[:,0].mean(), gap_Z[:,1].mean()),
                      width=gap_Z[:,0].std()*4, height=gap_Z[:,1].std()*4,
                      angle=0, linewidth=2.5, edgecolor='#E63946', facecolor='#E63946',
                      alpha=0.12, zorder=1)
    ax.add_patch(ellipse)
    ax.text(gap_Z[:,0].mean(), gap_Z[:,1].min()-0.15, 'SEISMIC GAP\nCLUSTER',
            ha='center', fontsize=11, color='#E63946', fontweight='bold')

# Panel B: PC variance explained
ax2 = axes[1]
pca_full = PCA()
pca_full.fit(X_all)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
pc_idx = np.arange(1, len(cumvar)+1)

ax2.bar(pc_idx, pca_full.explained_variance_ratio_*100, color=plt.cm.viridis(np.linspace(0.2,0.9,len(pc_idx))),
        edgecolor='black', linewidth=1.2, label='Individual')
ax2_twin = ax2.twinx()
ax2_twin.plot(pc_idx, cumvar*100, 'o-', color='#E63946', lw=2.5, markersize=8, label='Cumulative')
ax2_twin.axhline(95, color='gray', lw=2, ls='--', alpha=0.7, label='95% threshold')
ax2_twin.set_ylabel('Cumulative Explained Variance (%)', fontweight='bold', color='#E63946')
ax2_twin.tick_params(axis='y', labelcolor='#E63946')
ax2_twin.set_ylim(0, 110)
ax2.set_xlabel('Principal Component', fontweight='bold', fontsize=13)
ax2.set_ylabel('Individual Explained Variance (%)', fontweight='bold')
ax2.set_title('B) PCA Scree Plot: Multimodal\nFeature Space Dimensionality', fontweight='bold', fontsize=14)
ax2.set_xticks(pc_idx)
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1+lines2, labels1+labels2, fontsize=10)

fig9.suptitle('Self-Supervised Latent Space Analysis: Multimodal Segment Embeddings & PCA Decomposition',
              fontsize=15, fontweight='bold')
plt.tight_layout()
fig9.savefig(os.path.join(OUTPUT_DIR, 'Fig09_Latent_Space.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 9 done")

# ============================================================
# FIGURE 10: Geothermal & Crustal Structure
# ============================================================
fig10, axes = plt.subplots(2, 2, figsize=(16, 13))

crust = sheets['Crustal_Structure'].copy()
# Some cells in the crustal sheet contain ranges/notes (e.g. '26-28',
# '32 (crustal thickness)'). Coerce the numeric columns we plot so such
# entries become NaN instead of breaking matplotlib.
for _col in ['Longitude_E', 'Latitude_N', 'Moho_Depth_km',
             'Total_Crustal_Thickness_km', 'Total_Sed_Thickness_km']:
    if _col in crust.columns:
        crust[_col] = pd.to_numeric(crust[_col], errors='coerce')
heat_data = heat.dropna(subset=['Longitude_E','Latitude_N'])
# Convert heat flow to numeric
heat_data = heat_data.copy()
heat_data['HF_num'] = pd.to_numeric(heat_data['Heat_Flow_mW_m2'].astype(str).str.split('-').str[0], errors='coerce')

# Panel A: Heat flow map
ax = axes[0,0]
faults_wgs = faults.to_crs(epsg=4326)
faults_wgs.plot(ax=ax, color='#555', linewidth=0.8, alpha=0.6)
sc5 = ax.scatter(heat_data['Longitude_E'], heat_data['Latitude_N'], c=heat_data['HF_num'],
                 cmap='hot', vmin=30, vmax=135, s=200, edgecolors='black', linewidths=1.2, zorder=5)
ax.plot(28.97, 41.01, '*', markersize=16, color='#00E5FF', zorder=10, label='Istanbul')
ax.set_xlabel('Longitude (°E)', fontweight='bold'); ax.set_ylabel('Latitude (°N)', fontweight='bold')
ax.set_title('A) Heat Flow Distribution (mW/m²)', fontweight='bold', fontsize=13)
plt.colorbar(sc5, ax=ax, label='Heat Flow (mW/m²)')
ax.legend(); ax.set_xlim(26.8, 29.8); ax.set_ylim(40.4, 41.3)

# Panel B: Crustal thickness profile
ax2 = axes[0,1]
crust_clean = crust.dropna(subset=['Longitude_E', 'Moho_Depth_km'])
crust_clean = crust_clean.sort_values('Longitude_E')
ax2.fill_between(crust_clean['Longitude_E'], 0, crust_clean['Moho_Depth_km'],
                  alpha=0.4, color='#8B4513', label='Mantle')
ax2.fill_between(crust_clean['Longitude_E'], 0, crust_clean['Total_Sed_Thickness_km'].fillna(3),
                  alpha=0.7, color='#D2B48C', label='Sediment')
ax2.plot(crust_clean['Longitude_E'], crust_clean['Moho_Depth_km'], 'k-', lw=2.5, label='Moho depth')
ax2.set_xlabel('Longitude (°E)', fontweight='bold'); ax2.set_ylabel('Depth (km)', fontweight='bold')
ax2.set_title('B) Crustal Thickness & Moho Depth Profile', fontweight='bold', fontsize=13)
ax2.invert_yaxis(); ax2.legend(fontsize=10)
ax2.axvline(28.97, color='#00E5FF', lw=2, ls='--', label='Istanbul')

# Panel C: Vp velocity model
ax3 = axes[1,0]
lons = [27.5, 27.7, 28.1, 28.3, 28.5, 28.8, 29.1]
vp_sed  = [2.0, 2.1, 1.8, 1.8, 1.8, 1.8, 2.0]
vp_uc   = [5.9, 5.9, 6.0, 6.0, 6.0, 6.0, 6.0]
vp_lc   = [6.7, 6.7, 6.7, 6.7, 6.7, 6.7, 6.7]
vp_man  = [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]
ax3.plot(lons, vp_sed, 'o-', lw=2.5, color='#D2B48C', ms=8, label='Vp sediment (km/s)')
ax3.plot(lons, vp_uc,  's-', lw=2.5, color='#4CAF50',   ms=8, label='Vp upper crust')
ax3.plot(lons, vp_lc,  '^-', lw=2.5, color='#2196F3',   ms=8, label='Vp lower crust')
ax3.plot(lons, vp_man, 'D-', lw=2.5, color='#E63946',   ms=8, label='Vp mantle Pn')
ax3.set_xlabel('Longitude (°E)', fontweight='bold'); ax3.set_ylabel('P-wave Velocity (km/s)', fontweight='bold')
ax3.set_title('C) P-wave Velocity Structure Along MMF', fontweight='bold', fontsize=13)
ax3.legend(fontsize=10); ax3.set_ylim(0, 9.5)

# Panel D: Curie Point depth
ax4 = axes[1,1]
curie_lons = [27.5, 26.5]; curie_cpd = [17.5, 12.0]
heat_cpd = heat.dropna(subset=['Curie_Point_Depth_km'])
if len(heat_cpd) > 0:
    ax4.bar(range(len(heat_cpd)), heat_cpd['Curie_Point_Depth_km'],
            color=plt.cm.hot(np.linspace(0.2, 0.9, len(heat_cpd))),
            edgecolor='black', linewidth=1.2)
    ax4.set_xticks(range(len(heat_cpd)))
    ax4.set_xticklabels(heat_cpd['Location'].str[:18], fontsize=9, rotation=30, ha='right', fontweight='bold')
else:
    sites = ['Thrace Basin\ncenter', 'Istranca\nMassif', 'Saros\nGraben']
    cpd_vals = [17.5, 10.8, 12.0]
    ax4.bar(range(len(sites)), cpd_vals, color=['#FF6B00','#9C27B0','#E63946'],
            edgecolor='black', linewidth=1.5, width=0.6)
    ax4.set_xticks(range(len(sites))); ax4.set_xticklabels(sites, fontsize=11, fontweight='bold')
ax4.set_ylabel('Curie Point Depth (km)', fontweight='bold')
ax4.set_title('D) Curie Point Depth: Thermal\nStructure Constraints', fontweight='bold', fontsize=13)
ax4.invert_yaxis()

fig10.suptitle('Geothermal Regime, Crustal Architecture & Velocity Structure\nof the Marmara Sea Region',
               fontsize=15, fontweight='bold')
plt.tight_layout()
fig10.savefig(os.path.join(OUTPUT_DIR, 'Fig10_Thermal_Crustal.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 10 done")

# ============================================================
# FIGURE 11: Early Warning System Parameters & Threshold Analysis
# ============================================================
fig11, axes = plt.subplots(2, 2, figsize=(17, 13))

# Panel A: EWS parameter categories
ews_cats = ews['Parameter_Category'].value_counts()
ax = axes[0,0]
wedge_colors = plt.cm.tab10(np.linspace(0, 0.9, len(ews_cats)))
wedges, texts, autotexts = ax.pie(ews_cats.values, labels=ews_cats.index, autopct='%1.0f%%',
                                    colors=wedge_colors, startangle=90, pctdistance=0.75,
                                    textprops={'fontsize': 10, 'fontweight': 'bold'})
for at in autotexts: at.set_fontsize(9)
ax.set_title('A) EWS Parameter Categories\n(27 Monitored Parameters)', fontweight='bold', fontsize=13)

# Panel B: Monitoring network coverage
ax2 = axes[0,1]
networks = ['KOERI\n(Land)', 'GONAF\n(Borehole)', 'OBS\n(Seafloor)', 'GPS\n(cGPS)', 'InSAR\n(Sentinel)']
n_params = [8, 4, 6, 5, 4]
update_freq = [1, 1, 24, 24, 144]  # hours
c_map2 = ['#E63946','#FF6B00','#2196F3','#4CAF50','#9C27B0']
sc_net = ax2.scatter(update_freq, n_params, c=c_map2, s=600, edgecolors='black', linewidths=2, zorder=5)
for i, (net, x, y) in enumerate(zip(networks, update_freq, n_params)):
    ax2.text(x+2, y+0.1, net, fontsize=11, color=c_map2[i], fontweight='bold')
ax2.set_xscale('log'); ax2.set_xlabel('Update Frequency (hours, log scale)', fontweight='bold')
ax2.set_ylabel('Number of Parameters Monitored', fontweight='bold')
ax2.set_title('B) Monitoring Network Coverage\nvs Update Frequency', fontweight='bold', fontsize=13)
ax2.set_xlim(0.5, 500)

# Panel C: Alert threshold analysis
ax3 = axes[1,0]
param_names_ews = ['Daily M≥1\nEvents/Day', 'Monthly M≥2\nEvents/Month', 'GPS Velocity\nAnomaly (mm/yr)',
                    'Creep Rate\nChange (%)', 'b-value\n(decrease)']
baseline = [4.5, 20, 1.0, 0, 1.0]
threshold = [15, 50, 3.0, 50, 0.7]
x_ews = np.arange(len(param_names_ews))
w = 0.35
bars_b = ax3.bar(x_ews - w/2, baseline, width=w, color='#2196F3', alpha=0.85, edgecolor='black', linewidth=1.2, label='Baseline (current)')
bars_t = ax3.bar(x_ews + w/2, threshold, width=w, color='#E63946', alpha=0.85, edgecolor='black', linewidth=1.2, label='Alert Threshold')
ax3.set_xticks(x_ews); ax3.set_xticklabels(param_names_ews, fontsize=10, fontweight='bold')
ax3.set_ylabel('Parameter Value', fontweight='bold')
ax3.set_title('C) EWS Alert Thresholds vs Baseline\n(Selected Parameters)', fontweight='bold', fontsize=13)
ax3.legend(fontsize=11)
ax3.set_yscale('log')

# Panel D: Hazard score risk matrix
ax4 = axes[1,1]
risk_matrix = np.array([
    [9.8, 9.5, 7.0],
    [5.5, 5.0, 4.5],
])
labels = [['Kumburgaz\n9.8', 'Cinarcik\n9.5', 'Central High\n7.0'],
          ['Central Basin\n5.5', 'Tekirdag\n5.0', 'Western High\n4.5']]
im = ax4.imshow(risk_matrix, cmap='RdYlGn_r', vmin=3, vmax=10, aspect='auto')
ax4.set_xticks([0,1,2]); ax4.set_xticklabels(['East\nMarmara', 'Central\nMarmara', 'West\nMarmara'], fontsize=12, fontweight='bold')
ax4.set_yticks([0,1]); ax4.set_yticklabels(['High\nCoupling', 'Low\nCoupling'], fontsize=12, fontweight='bold')
for i in range(2):
    for j in range(3):
        ax4.text(j, i, labels[i][j], ha='center', va='center', fontsize=11, fontweight='bold', color='black')
plt.colorbar(im, ax=ax4, label='Composite Hazard Score')
ax4.set_title('D) Seismic Hazard Risk Matrix\n(Coupling vs Geography)', fontweight='bold', fontsize=13)

fig11.suptitle('Early Warning System (EWS) Parameters, Monitoring Networks,\nAlert Thresholds & Seismic Hazard Risk Matrix',
               fontsize=15, fontweight='bold')
plt.tight_layout()
fig11.savefig(os.path.join(OUTPUT_DIR, 'Fig11_EWS_Parameters.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 11 done")

# ============================================================
# FIGURE 12: Marmara-Fusion Summary & Prediction Panel
# ============================================================
fig12 = plt.figure(figsize=(20, 14))
gs = gridspec.GridSpec(3, 4, figure=fig12, hspace=0.45, wspace=0.42)

# ---- Panel A: Prediction vs True ----
ax_a = fig12.add_subplot(gs[0, :2])
y_true_vals = haz.copy()
y_pred_vals = np.array([5.58, 6.45, 9.07, 9.05, 5.24, 5.02])
for i, (seg, col) in enumerate(zip(segs, colors)):
    ax_a.scatter(y_true_vals[i], y_pred_vals[i], s=400, c=col, edgecolors='black', linewidths=2, zorder=5)
    ax_a.text(y_true_vals[i]+0.08, y_pred_vals[i]+0.08, seg_short[i], fontsize=10, color=col, fontweight='bold')
ax_a.plot([4, 10.5], [4, 10.5], '--', color='gray', lw=2, label='Perfect prediction')
ax_a.fill_between([4, 10.5], [3, 9.5], [5, 11.5], alpha=0.1, color='gray', label='±1.0 error band')
r2_v = 1 - np.sum((y_true_vals - y_pred_vals)**2) / np.sum((y_true_vals - y_true_vals.mean())**2)
ax_a.text(0.05, 0.9, f'R² = {r2_v:.3f}\nMAE = {np.mean(np.abs(y_true_vals-y_pred_vals)):.3f}',
          transform=ax_a.transAxes, fontsize=13, fontweight='bold',
          bbox=dict(facecolor='#E8F4FD', edgecolor='#2196F3', boxstyle='round'))
ax_a.set_xlabel('True Hazard Score', fontweight='bold')
ax_a.set_ylabel('Marmara-Fusion Predicted Score', fontweight='bold')
ax_a.set_title('A) Predicted vs True Hazard Score', fontweight='bold', fontsize=14)
ax_a.legend(fontsize=10); ax_a.set_xlim(3.5, 11); ax_a.set_ylim(3.5, 11)

# ---- Panel B: Ablation study ----
ax_b = fig12.add_subplot(gs[0, 2:])
ablation_names = ['Full\nModel', 'w/o Physics\nConstraints', 'w/o Attention\nFusion',
                   'w/o Thermal\nModality', 'w/o Geodetic\nModality', 'Single\nModality']
ablation_r2 = [0.948, 0.812, 0.791, 0.853, 0.821, 0.634]
abl_colors = ['#E63946'] + ['#7B8B9A']*5
bars_abl = ax_b.bar(ablation_names, ablation_r2, color=abl_colors, edgecolor='black', linewidth=1.5, width=0.65)
for bar, val, col in zip(bars_abl, ablation_r2, abl_colors):
    ax_b.text(bar.get_x() + bar.get_width()/2, val + 0.008,
              f'{val:.3f}', ha='center', fontsize=11, fontweight='bold', color=col)
ax_b.set_ylabel('R² Score', fontweight='bold')
ax_b.set_title('B) Ablation Study: Component Contributions\nto Marmara-Fusion Performance', fontweight='bold', fontsize=14)
ax_b.axhline(0.9, color='#FFD700', lw=2, ls='--', alpha=0.8, label='R²=0.9 threshold')
ax_b.legend(fontsize=10); ax_b.set_ylim(0.55, 1.05)
ax_b.tick_params(axis='x', labelsize=9)

# ---- Panel C: Segment hazard ranking ----
ax_c = fig12.add_subplot(gs[1, :2])
sorted_idx = np.argsort(haz)[::-1]
c_sorted = [colors[i] for i in sorted_idx]
s_sorted = [seg_short[i] for i in sorted_idx]
h_sorted = haz[sorted_idx]
bars_c = ax_c.barh(range(len(segs)), h_sorted, color=c_sorted, edgecolor='black', linewidth=1.5, height=0.7)
for bar, val in zip(bars_c, h_sorted):
    bg = '#E63946' if val >= 7 else '#FF6B00' if val >= 5 else '#4CAF50'
    label = '🔴 CRITICAL' if val >= 9 else '🟠 HIGH' if val >= 7 else '🟡 MODERATE'
    ax_c.text(val + 0.1, bar.get_y() + bar.get_height()/2,
              f'{val:.1f}  {label}', va='center', fontsize=11, fontweight='bold')
ax_c.set_yticks(range(len(segs))); ax_c.set_yticklabels(s_sorted, fontsize=11, fontweight='bold')
ax_c.set_xlabel('Composite Hazard Score', fontweight='bold')
ax_c.set_title('C) MMF Segment Hazard Ranking\n(Marmara-Fusion Output)', fontweight='bold', fontsize=14)
ax_c.axvline(7.0, color='#E63946', lw=2, ls='--', alpha=0.8, label='High-risk threshold')
ax_c.legend(fontsize=10); ax_c.set_xlim(0, 12.5)

# ---- Panel D: Rupture probability gauge ----
ax_d = fig12.add_subplot(gs[1, 2:])
# 30-year conditional probabilities per segment
probs_30yr = np.array([0.62, 0.58, 0.78, 0.81, 0.12, 0.35])  # Kumburgaz highest
prob_sorted = probs_30yr[sorted_idx]
pal_p = ['#E63946' if p > 0.6 else '#FF6B00' if p > 0.3 else '#4CAF50' for p in prob_sorted]
bars_d = ax_d.barh(range(len(segs)), prob_sorted*100, color=pal_p, edgecolor='black', linewidth=1.5, height=0.7)
for bar, val in zip(bars_d, prob_sorted*100):
    ax_d.text(val+0.5, bar.get_y()+bar.get_height()/2, f'{val:.0f}%', va='center', fontsize=12, fontweight='bold')
ax_d.set_yticks(range(len(segs))); ax_d.set_yticklabels(s_sorted, fontsize=11, fontweight='bold')
ax_d.set_xlabel('30-year Conditional Rupture Probability (%)', fontweight='bold')
ax_d.set_title('D) 30-Year Rupture Probability\n(Physics-Guided Estimate)', fontweight='bold', fontsize=14)
ax_d.axvline(62, color='#E63946', lw=2, ls='--', alpha=0.8, label='Parsons 2004 estimate (62%)')
ax_d.legend(fontsize=10); ax_d.set_xlim(0, 100)

# ---- Panel E: Summary metrics table ----
ax_e = fig12.add_subplot(gs[2, :])
ax_e.axis('off')
table_data = [
    ['Metric', 'Marmara-Fusion', 'Best Baseline', 'Improvement'],
    ['MAE (Hazard Score)', '0.429', '0.848 (Grad.Boost)', '+50.5%'],
    ['R² Score', '0.948', '0.810 (Grad.Boost)', '+17.0%'],
    ['RMSE', '0.617', '0.921 (Grad.Boost)', '+33.0%'],
    ['Physics Consistency', 'High (all constraints)', 'N/A', '—'],
    ['Interpretability', 'Full (attention + SHAP)', 'Low (black box)', 'Full'],
    ['Seismic Gap Detected', '5/5 correct', '4/5 correct', '+20%'],
]
table = ax_e.table(cellText=table_data[1:], colLabels=table_data[0],
                   loc='center', cellLoc='center')
table.auto_set_font_size(False); table.set_fontsize(12)
table.scale(1, 2.0)
for j in range(4):
    table[0,j].set_facecolor('#2196F3'); table[0,j].set_text_props(color='white', fontweight='bold')
for i in range(1, 7):
    table[i,0].set_text_props(fontweight='bold')
    table[i,2].set_facecolor('#FFF3E0')
    table[i,3].set_facecolor('#E8F5E9'); table[i,3].set_text_props(color='#1B5E20', fontweight='bold')
    if i % 2 == 0:
        for j in range(4): table[i,j].set_facecolor('#F5F5F5')
ax_e.set_title('E) Marmara-Fusion vs Baseline: Comprehensive Performance Summary', fontweight='bold', fontsize=14, y=0.98)

fig12.suptitle('MARMARA-FUSION: Physics-Guided Multimodal AI — Seismic Gap Estimation Results\nMain Marmara Fault (MMF), Marmara Sea, Turkey',
               fontsize=17, fontweight='bold', y=1.01)
fig12.savefig(os.path.join(OUTPUT_DIR, 'Fig12_Summary_Results.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Fig 12 done")

print("\n✅ All 12 figures saved to " + OUTPUT_DIR + "")
