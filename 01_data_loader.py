"""
Marmara-Fusion: Data Loader and Multimodal Tensor Builder
==========================================================
Part of the Marmara-Fusion framework for physics-guided seismic gap estimation.

This module loads the three input datasets (fault shapefile, basin shapefile,
Excel geophysical database), aggregates 421 fault traces into 6 major MMF
segments, computes physics-derived features, and constructs five normalized
modality tensors (Geometry, Geodetic, Seismicity, Thermal, Basin).

Repository : https://github.com/shaheengeolo/Marmara-Fusion
Authors    : Shaheen M. Saleh Ahmed, Hakan Güneyli, Hatice Karakilcik
License    : MIT
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# ===========================================================================
# CONFIG  ---  EDIT THESE PATHS IF YOU MOVE THE PROJECT
# ===========================================================================
# Root data folder (everything else is built relative to it). Using a raw
# string (r"...") so Windows back-slashes are taken literally.
DATA_DIR = r"C:\Users\shahe\Desktop\manuscipts for publication\Marmara Self learning multimodal\Data"

# Where figures / result files will be written. Created automatically.
OUTPUT_DIR = r"C:\Users\shahe\Desktop\manuscipts for publication\Marmara Self learning multimodal\Figures"

# Individual input files. os.path.join keeps these OS-independent.
XLSX = os.path.join(DATA_DIR, "Marmara_Sea_Geophysical_Geological_Database.xlsx")

FAULT_SHP = os.path.join(
    DATA_DIR,
    "Marmara_Faults_GeoParams_VERIFIED",
    "Marmara_Faults_GeoParams.shp",
)

BASIN_SHP = os.path.join(
    DATA_DIR,
    "Marmara_SubBasins_edges_aligned_with_attributes",
    "Marmara_SubBasins_edges_aligned_with_attributes.shp",
)

# Make sure the output folder exists.
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _check_paths():
    """Fail early with a clear message if any input file is missing."""
    missing = [p for p in (XLSX, FAULT_SHP, BASIN_SHP) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "The following input file(s) were not found. Please check the "
            "paths in the CONFIG block of 01_data_loader.py:\n  - "
            + "\n  - ".join(missing)
        )


# ===========================================================================
def load_all_data():
    """Load all geospatial and tabular data."""
    _check_paths()

    faults = gpd.read_file(FAULT_SHP)
    basins = gpd.read_file(BASIN_SHP)

    sheets = {}
    for s in ['Fault_Segments', 'Historical_Earthquake', 'Crustal_Structure',
              'GPS_Geodetic', 'Heat_Flow_Thermal', 'Seismicity_Parameters',
              'Basin_Morphotectonics', 'EWS_Parameters', 'Regional_Tectonics']:
        sheets[s] = pd.read_excel(XLSX, sheet_name=s)

    return faults, basins, sheets


def build_segment_feature_matrix(faults_gdf, sheets):
    """
    Construct per-segment multimodal feature matrix.
    Each segment gets: geometry, geomechanical, geodetic, thermal, seismicity features.
    """
    seg_stats = faults_gdf.groupby('Fault_Segm').agg(
        total_length_km=('length_km', 'sum'),
        mean_strike=('STRIKE', 'mean'),
        mean_dip=('DIP', 'mean'),
        mean_rake=('RAKE', 'mean'),
        mean_slip_rate=('SLIP_RT', 'mean'),
        mean_slip_deficit=('SLIP_DEF', 'mean'),
        mean_coupling=('COUPLING', 'mean'),
        mean_lock_depth=('LOCK_DEP', 'mean'),
        mean_creep=('CREEP_RT', 'mean'),
        mean_char_mw=('CHAR_MW', 'mean'),
        mean_micro_rate=('MICRO_RT', 'mean'),
        mean_coulomb=('COUL_MP', 'mean'),
        mean_vp_vs=('VP_VS', 'mean'),
        mean_sed_km=('SED_KM', 'mean'),
        mean_hf=('HF_MWM2', 'mean'),
        mean_haz_score=('HAZ_SCOR', 'mean'),
        lock_status_mode=('LOCK_ST', lambda x: x.mode()[0] if len(x) > 0 else 0),
        n_subsegments=('length_km', 'count'),
    ).reset_index()

    # Physics-derived features
    seg_stats['elapsed_frac'] = seg_stats['mean_slip_deficit'] / (seg_stats['mean_slip_rate'] * 259 + 1e-9)
    seg_stats['moment_accumulation'] = seg_stats['mean_coupling'] * seg_stats['mean_slip_rate'] * 3e10 * seg_stats['total_length_km'] * 1000 * 18000
    seg_stats['seismic_gap_score'] = seg_stats['mean_coupling'] * (1 - seg_stats['mean_creep'] / (seg_stats['mean_slip_rate'] + 1e-3))
    seg_stats['thermal_index'] = seg_stats['mean_hf'] / (seg_stats['mean_sed_km'] + 1)
    seg_stats['rupture_probability'] = (seg_stats['mean_coulomb'] + 0.1) * seg_stats['mean_coupling']

    # Target: seismic gap state (binary)
    seg_stats['gap_state_binary'] = seg_stats['Fault_Segm'].apply(
        lambda x: 1 if 'Cinarcik' in x or 'Central' in x or 'Kumburgaz' in x else 0
    )

    return seg_stats


def prepare_multimodal_tensors(seg_df):
    """
    Build 5 modality tensors for the fusion model. Returns normalized arrays.
    """
    geo_cols     = ['mean_strike', 'mean_dip', 'mean_rake', 'total_length_km', 'mean_lock_depth']
    kine_cols    = ['mean_slip_rate', 'mean_slip_deficit', 'mean_coupling', 'mean_creep', 'elapsed_frac']
    seis_cols    = ['mean_micro_rate', 'mean_char_mw', 'mean_coulomb', 'rupture_probability', 'mean_haz_score']
    thermal_cols = ['mean_hf', 'mean_sed_km', 'mean_vp_vs', 'thermal_index', 'lock_status_mode']
    basin_cols   = ['mean_slip_rate', 'moment_accumulation', 'seismic_gap_score', 'mean_coulomb', 'n_subsegments']

    scaler = StandardScaler()
    imp = SimpleImputer(strategy='median')

    modalities = {}
    for name, cols in [('geometry', geo_cols), ('geodetic', kine_cols),
                       ('seismicity', seis_cols), ('thermal', thermal_cols),
                       ('basin', basin_cols)]:
        X = seg_df[cols].values.astype(float)
        X = imp.fit_transform(X)
        X = scaler.fit_transform(X)
        modalities[name] = X

    return modalities


def get_segment_labels_and_metadata(seg_df):
    """Extract segment names and hazard labels."""
    label_map = {
        'Cinarcik_Basin_segment':  {'label': 'CASCADE_HIGH', 'haz': 9.5, 'gap': True},
        'Central_Basin_segment':   {'label': 'CREEP_BUFFER', 'haz': 5.5, 'gap': True},
        'Kumburgaz_Basin_segment': {'label': 'CASCADE_HIGH', 'haz': 9.8, 'gap': True},
        'Tekirdag_Basin_segment':  {'label': 'INTERACTING',  'haz': 5.0, 'gap': False},
        'Westren_High_segment':    {'label': 'CREEP_BUFFER', 'haz': 4.5, 'gap': True},
        'Central_High_segment':    {'label': 'CASCADE_HIGH', 'haz': 7.0, 'gap': True},
    }
    seg_df['haz_label'] = seg_df['Fault_Segm'].map(lambda x: label_map.get(x, {}).get('label', 'UNKNOWN'))
    seg_df['haz_score'] = seg_df['Fault_Segm'].map(lambda x: label_map.get(x, {}).get('haz', 5.0))
    seg_df['is_gap']    = seg_df['Fault_Segm'].map(lambda x: label_map.get(x, {}).get('gap', False))
    return seg_df


if __name__ == '__main__':
    faults, basins, sheets = load_all_data()
    seg_df = build_segment_feature_matrix(faults, sheets)
    seg_df = get_segment_labels_and_metadata(seg_df)
    modalities = prepare_multimodal_tensors(seg_df)
    print("=== MARMARA-FUSION: Data Loaded ===")
    print(f"Fault segments: {len(seg_df)}")
    print(f"Total fault traces: {len(faults)}")
    print(f"Sub-basins: {len(basins)}")
    print(f"Modality shapes: {[(k, v.shape) for k, v in modalities.items()]}")
    print(seg_df[['Fault_Segm', 'total_length_km', 'mean_coupling', 'haz_score', 'is_gap']].to_string())
