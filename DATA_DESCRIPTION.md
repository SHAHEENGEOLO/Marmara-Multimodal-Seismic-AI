# Data Description — Marmara Geophysical Database

This folder contains the complete input dataset for the Marmara-Fusion framework. All observations are derived from previously published, DOI-verified sources. No new primary field data were collected for this study.

---

## File Inventory

| File | Format | Size | Contents |
|------|--------|------|----------|
| `Marmara_Sea_Geophysical_Geological_Database.xlsx` | Excel (.xlsx) | ~120 KB | 10 thematic sheets, 50 DOI-verified references |
| `Marmara_Faults_GeoParams_VERIFIED/*.shp` | ESRI Shapefile | ~2 MB | 421 fault traces, 30 attributes per trace |
| `Marmara_SubBasins_edges_aligned_with_attributes/*.shp` | ESRI Shapefile | ~50 KB | 6 sub-basin polygons |

---

## 1. Fault Segment Shapefile

**Path:** `Marmara_Faults_GeoParams_VERIFIED/Marmara_Faults_GeoParams.shp`  
**CRS:** EPSG:32633 (UTM Zone 33N)  
**Records:** 421 fault traces  
**Source:** Compiled from Gasperini et al. (2021), Yamamoto et al. (2017, 2022), Le Pichon et al. (2003)

### Attribute Table

| Field | Type | Unit | Description |
|-------|------|------|-------------|
| `Fault_Segm` | String | — | Segment name (6 unique segments) |
| `length_km` | Float | km | Individual trace length |
| `STRIKE` | Float | ° | Fault strike azimuth |
| `DIP` | Float | ° | Fault dip angle |
| `RAKE` | Float | ° | Slip vector rake angle |
| `SLIP_RT` | Float | mm/yr | Interseismic slip rate |
| `SLIP_DEF` | Float | mm | Accumulated elastic slip deficit |
| `COUPLING` | Float | [0–1] | Interseismic coupling ratio χ |
| `LOCK_DEP` | Float | km | Seismogenic locking depth |
| `LOCK_ST` | Integer | 0/1 | Locking status (1 = locked) |
| `CREEP_RT` | Float | mm/yr | Aseismic creep rate |
| `CHAR_MW` | Float | Mw | Characteristic earthquake magnitude |
| `MICRO_RT` | Float | events/yr | Microseismicity rate |
| `COUL_MP` | Float | MPa | Coulomb stress perturbation |
| `VP_VS` | Float | — | Vp/Vs ratio |
| `SED_KM` | Float | km | Sediment thickness |
| `HF_MWM2` | Float | mW/m² | Surface heat flow |
| `HAZ_SCOR` | Float | [0–10] | Composite hazard score |

### Segment Summary

| Segment Name | Traces | Total Length (km) | Coupling χ |
|-------------|:------:|:-----------------:|:----------:|
| Cinarcik_Basin_segment | 112 | 119.0 | 0.97 |
| Central_Basin_segment | 98 | 162.9 | 0.22 |
| Kumburgaz_Basin_segment | 76 | 87.4 | 1.00 |
| Tekirdag_Basin_segment | 65 | 79.0 | 0.43 |
| Central_High_segment | 42 | 27.6 | 0.53 |
| Westren_High_segment | 28 | 10.3 | 0.30 |

---

## 2. Excel Geophysical Database

**Path:** `Marmara_Sea_Geophysical_Geological_Database.xlsx`  
**Sheets:** 10  
**References:** 50 DOI-verified publications (2000–2025)

### Sheet Descriptions

#### Sheet 1: `Fault_Segments` (18 records)
Segment-level kinematic and geometric parameters. Primary sources: Ergintav et al. (2014), Yamamoto et al. (2017, 2022).

#### Sheet 2: `Historical_Earthquake` (54 records)
Catalog of historical and instrumentally recorded earthquakes (400 AD – 2025, M ≥ 5.5) along the MMF corridor. Sources: Ambraseys (2002), Parsons (2004), Soysal et al. (1981), Martínez-Garzón et al. (2025).

Key columns: `Year`, `Mw_Estimated`, `Epicenter_Lon_E`, `Epicenter_Lat_N`, `Rupture_Length_km`, `Associated_Fault_Segment`.

#### Sheet 3: `Crustal_Structure` (24 records)
Crustal thickness profiles from seismic refraction, receiver functions, and gravity modeling. Sources: Yamamoto et al. (2022), Le Pichon et al. (2003).

Key columns: `Longitude_E`, `Latitude_N`, `Moho_Depth_km`, `Total_Crustal_Thickness_km`, `Total_Sed_Thickness_km`, `Vp_Sediment_km_s`.

#### Sheet 4: `GPS_Geodetic` (13 records)
Geodetic observations of interseismic deformation. Sources: Ergintav et al. (2014), Klein et al. (2017), Yamamoto et al. (2019).

Key columns: `Segment`, `Slip_Rate_mm_yr`, `Coupling_Ratio`, `Accumulated_Deficit_mm`.

#### Sheet 5: `Heat_Flow_Thermal` (16 records)
Heat flow measurements across the Marmara Sea corridor. Sources: various oceanographic surveys (see Verified_References sheet).

Key columns: `Longitude_E`, `Latitude_N`, `Heat_Flow_mW_m2`, `Thermal_Conductivity`, `Curie_Depth_km`.

#### Sheet 6: `Seismicity_Parameters` (68 records)
Seismicity statistics including b-values, recurrence intervals, and focal mechanism solutions. Sources: Schmittbuhl et al. (2016), KOERI catalog.

Key columns: `Segment`, `b_value`, `Seismicity_Rate`, `Max_Depth_km`, `Focal_Mechanism`.

#### Sheet 7: `Basin_Morphotectonics` (9 records)
Basin-scale morphological and tectonic parameters. Sources: Le Pichon et al. (2003), Gasperini et al. (2021).

Key columns: `Basin_Name`, `Basin_Type`, `Length_km`, `Width_km`, `Max_Depth_m`, `Subsidence_Rate_mm_yr`.

#### Sheet 8: `EWS_Parameters` (27 records)
Early Warning System configuration parameters for operational deployment within KOERI/GONAF infrastructure.

#### Sheet 9: `Regional_Tectonics` (29 records)
Regional-scale tectonic parameters for the broader North Anatolian Fault system and Anatolia–Eurasia plate boundary.

#### Sheet 10: `Verified_References` (50 records)
Complete DOI-verified reference list for all data sources, validated via CrossRef API.

---

## 3. Sub-Basin Shapefile

**Path:** `Marmara_SubBasins_edges_aligned_with_attributes/Marmara_SubBasins_edges_aligned_with_attributes.shp`  
**CRS:** EPSG:32633 (UTM Zone 33N)  
**Records:** 6 sub-basin polygons

Polygons delineating the six major pull-apart basins and intervening structural highs along the MMF.

---

## Data Provenance

All geophysical observations are compiled from published sources. Key references:

- Ambraseys, N.N. (2002). *Bull. Seismol. Soc. Am.*, 92(1), 1–18. https://doi.org/10.1785/0120000843
- Ergintav, S. et al. (2014). *Geophys. Res. Lett.*, 41(16), 5783–5788. https://doi.org/10.1002/2014GL060985
- Gasperini, L. et al. (2021). *Mediterr. Geosci. Rev.*, 3, 29–44. https://doi.org/10.1007/s42990-021-00048-7
- Klein, E. et al. (2017). *Geophys. Res. Lett.*, 44(7), 3100–3108. https://doi.org/10.1002/2017GL072777
- Le Pichon, X. et al. (2003). *J. Geophys. Res.*, 108(B4), 2179. https://doi.org/10.1029/2002JB001862
- Martínez-Garzón, P. et al. (2025). *Science*. https://doi.org/10.1126/science.adz0072
- Parsons, T. (2004). *J. Geophys. Res.*, 109(B5), B05304. https://doi.org/10.1029/2003JB002667
- Schmittbuhl, J. et al. (2016). *Geochem. Geophys. Geosyst.*, 17(3), 954–965. https://doi.org/10.1002/2015GC006120
- Yamamoto, Y. et al. (2017). *J. Geophys. Res.*, 122(3), 2069–2084. https://doi.org/10.1002/2016JB013608
- Yamamoto, Y. et al. (2022). *Geophys. J. Int.*, 228(1), 396–411. https://doi.org/10.1093/gji/ggab351
