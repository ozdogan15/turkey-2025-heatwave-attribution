// ============================================================
// 500hPa Circulation Analysis — Turkey 2025 Heatwave
// Google Earth Engine JavaScript
// ============================================================
// Produces:
//   1. 500hPa geopotential height anomaly during peak heat days
//   2. Composite map: Z500 anomaly + surface temperature anomaly
//   3. Time series of regional Z500 and T2m anomaly during JJA 2025
//   4. Comparison: 2025 peak vs 2000 peak (blocking pattern check)
//
// All exported to Google Drive folder: ERA5_500hPa_Turkey
//
// HOW TO USE:
//   Paste into GEE Code Editor and click Run.
//   Check the Tasks tab and click Run on each export task.
// ============================================================

// ── CONFIG ───────────────────────────────────────────────────

// Peak heatwave dates — adjust if you know the exact TX3d peak
// These are the 3 days centred on the regional TX3d maximum
// (from your station analysis: peak ~23 Jul 2025)
var PEAK_START = '2025-07-21';
var PEAK_END   = '2025-07-24';    // exclusive end date

// Wider heatwave window for context
var EVENT_START = '2025-07-01';
var EVENT_END   = '2025-08-01';

// Climatology baseline period (for anomaly calculation)
var CLIM_START_YEAR = 1991;
var CLIM_END_YEAR   = 2020;       // standard WMO 30-year baseline

// Comparison event: year 2000 peak (from your diagnostic: ~13 Jul)
var PEAK2000_START = '2000-07-11';
var PEAK2000_END   = '2000-07-14';

// Spatial domains
var TURKEY   = ee.Geometry.Rectangle([25.5, 35.5, 45.0, 43.0]);
var REGIONAL = ee.Geometry.Rectangle([20.0, 30.0, 55.0, 50.0]);  // wider for circulation

var DRIVE_FOLDER = 'ERA5_500hPa_Turkey';
var SCALE_DEG    = 0.25;   // ERA5 native resolution (~28km)
var SCALE_M      = 27830;  // metres equivalent

// ── LOAD ERA5 DAILY ──────────────────────────────────────────
// ERA5 daily data in GEE: ECMWF/ERA5/DAILY
// Available variables include:
//   mean_2m_air_temperature
//   geopotential_at_500hPa  (m²/s²  — divide by 9.80665 for metres)

var era5_daily = ee.ImageCollection('ECMWF/ERA5/DAILY');

// ── HELPER: geopotential → geopotential height (m) ───────────
function toZ500(img) {
  return img.select('geopotential_at_500hPa')
            .divide(9.80665)
            .rename('z500')
            .copyProperties(img, ['system:time_start', 'system:time_end']);
}

function toT2m(img) {
  // Convert Kelvin → Celsius
  return img.select('mean_2m_air_temperature')
            .subtract(273.15)
            .rename('t2m')
            .copyProperties(img, ['system:time_start', 'system:time_end']);
}

// ── STEP 1: COMPUTE CLIMATOLOGY (1991–2020) ──────────────────
// Daily climatology: mean Z500 and T2m for each calendar day
// GEE approach: filter to baseline years, compute mean

// For each Julian day (or month, for smoother climatology)
// We use monthly climatology — simpler and sufficient for
// identifying anomalies at the heatwave timescale

var clim_collection = era5_daily
  .filter(ee.Filter.calendarRange(CLIM_START_YEAR, CLIM_END_YEAR, 'year'))
  .filter(ee.Filter.calendarRange(6, 8, 'month'));  // JJA only

var z500_clim = clim_collection.map(toZ500).mean().rename('z500_clim');
var t2m_clim  = clim_collection.map(toT2m).mean().rename('t2m_clim');

print('Climatology computed (JJA mean, ' +
      CLIM_START_YEAR + '–' + CLIM_END_YEAR + ')');

// ── STEP 2: PEAK HEATWAVE COMPOSITE (2025) ───────────────────
var peak2025 = era5_daily
  .filterDate(PEAK_START, PEAK_END);

var z500_peak2025 = peak2025.map(toZ500).mean().rename('z500_peak');
var t2m_peak2025  = peak2025.map(toT2m).mean().rename('t2m_peak');

// Anomalies from climatology
var z500_anom_2025 = z500_peak2025.subtract(z500_clim).rename('z500_anom');
var t2m_anom_2025  = t2m_peak2025.subtract(t2m_clim).rename('t2m_anom');

print('2025 peak composite: ' + PEAK_START + ' to ' + PEAK_END);

// ── STEP 3: YEAR 2000 COMPOSITE (comparison) ─────────────────
var peak2000 = era5_daily
  .filterDate(PEAK2000_START, PEAK2000_END);

var z500_peak2000 = peak2000.map(toZ500).mean().rename('z500_peak');
var t2m_peak2000  = peak2000.map(toT2m).mean().rename('t2m_peak');

var z500_anom_2000 = z500_peak2000.subtract(z500_clim).rename('z500_anom');
var t2m_anom_2000  = t2m_peak2000.subtract(t2m_clim).rename('t2m_anom');

print('2000 peak composite: ' + PEAK2000_START + ' to ' + PEAK2000_END);

// ── STEP 4: JJA 2025 TIME SERIES ─────────────────────────────
// Daily regional mean Z500 and T2m anomaly over Turkey
var jja2025 = era5_daily
  .filterDate(EVENT_START, EVENT_END);

var z500_ts = jja2025.map(function(img) {
  var z    = toZ500(img);
  var anom = z.subtract(z500_clim);
  var mean = anom.reduceRegion({
    reducer:   ee.Reducer.mean(),
    geometry:  TURKEY,
    scale:     SCALE_M,
    maxPixels: 1e9
  });
  return ee.Feature(null, {
    'date':      img.date().format('YYYY-MM-dd'),
    'z500_anom': mean.get('z500')
  });
});

var t2m_ts = jja2025.map(function(img) {
  var t    = toT2m(img);
  var anom = t.subtract(t2m_clim);
  var mean = anom.reduceRegion({
    reducer:   ee.Reducer.mean(),
    geometry:  TURKEY,
    scale:     SCALE_M,
    maxPixels: 1e9
  });
  return ee.Feature(null, {
    'date':     img.date().format('YYYY-MM-dd'),
    't2m_anom': mean.get('t2m')
  });
});

// Merge into one feature collection
var ts_merged = z500_ts.map(function(f) {
  var date   = f.get('date');
  var t2m_f  = t2m_ts.filter(ee.Filter.eq('date', date)).first();
  return f.set('t2m_anom', t2m_f.get('t2m_anom'));
});

print('JJA 2025 daily time series computed');

// ── STEP 5: VISUALISE IN CODE EDITOR ─────────────────────────

Map.setCenter(35.0, 39.0, 4);

// Z500 anomaly palette (blue = negative/trough, red = positive/ridge)
var z500_vis = {
  min: -150, max: 150,
  palette: ['#053061','#2166ac','#4393c3','#92c5de','#d1e5f0',
            '#ffffff',
            '#fddbc7','#f4a582','#d6604d','#b2182b','#67001f']
};

// T2m anomaly palette
var t2m_vis = {
  min: -6, max: 10,
  palette: ['#313695','#4575b4','#74add1','#abd9e9','#e0f3f8',
            '#ffffff',
            '#fee090','#fdae61','#f46d43','#d73027','#a50026']
};

// Z500 absolute height for reference
var z500_abs_vis = {min: 5400, max: 5900, palette: ['blue','white','red']};

Map.addLayer(z500_anom_2025.clip(REGIONAL), z500_vis,
             'Z500 anomaly 2025 peak (m)');
Map.addLayer(t2m_anom_2025.clip(REGIONAL), t2m_vis,
             'T2m anomaly 2025 peak (°C)');
Map.addLayer(z500_peak2025.clip(REGIONAL), z500_abs_vis,
             'Z500 absolute 2025 peak (m)', false);
Map.addLayer(z500_anom_2000.clip(REGIONAL), z500_vis,
             'Z500 anomaly 2000 peak (m)', false);
Map.addLayer(t2m_anom_2000.clip(REGIONAL), t2m_vis,
             'T2m anomaly 2000 peak (°C)', false);

// Turkey boundary for reference
var turkey_outline = ee.Image().byte().paint({
  featureCollection: ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
    .filter(ee.Filter.eq('country_na', 'Turkey')),
  color: 1, width: 2
});
Map.addLayer(turkey_outline, {palette: ['black']}, 'Turkey border');

// Print regional mean anomalies for quick check
var z500_turkey_mean = z500_anom_2025.reduceRegion({
  reducer: ee.Reducer.mean(), geometry: TURKEY,
  scale: SCALE_M, maxPixels: 1e9
});
var t2m_turkey_mean = t2m_anom_2025.reduceRegion({
  reducer: ee.Reducer.mean(), geometry: TURKEY,
  scale: SCALE_M, maxPixels: 1e9
});
print('2025 peak — Turkey mean Z500 anomaly (m):', z500_turkey_mean);
print('2025 peak — Turkey mean T2m anomaly (°C):', t2m_turkey_mean);

var z500_2000_mean = z500_anom_2000.reduceRegion({
  reducer: ee.Reducer.mean(), geometry: TURKEY,
  scale: SCALE_M, maxPixels: 1e9
});
print('2000 peak — Turkey mean Z500 anomaly (m):', z500_2000_mean);

// ── STEP 6: EXPORT GEOTIFFS ───────────────────────────────────

// 2025 Z500 anomaly
Export.image.toDrive({
  image:          z500_anom_2025.toFloat().clip(REGIONAL),
  description:    'z500_anom_2025_peak',
  folder:         DRIVE_FOLDER,
  fileNamePrefix: 'z500_anom_2025_peak',
  region:         REGIONAL,
  scale:          SCALE_M,
  crs:            'EPSG:4326',
  fileFormat:     'GeoTIFF',
  maxPixels:      1e9
});

// 2025 T2m anomaly
Export.image.toDrive({
  image:          t2m_anom_2025.toFloat().clip(REGIONAL),
  description:    't2m_anom_2025_peak',
  folder:         DRIVE_FOLDER,
  fileNamePrefix: 't2m_anom_2025_peak',
  region:         REGIONAL,
  scale:          SCALE_M,
  crs:            'EPSG:4326',
  fileFormat:     'GeoTIFF',
  maxPixels:      1e9
});

// 2025 Z500 absolute
Export.image.toDrive({
  image:          z500_peak2025.toFloat().clip(REGIONAL),
  description:    'z500_abs_2025_peak',
  folder:         DRIVE_FOLDER,
  fileNamePrefix: 'z500_abs_2025_peak',
  region:         REGIONAL,
  scale:          SCALE_M,
  crs:            'EPSG:4326',
  fileFormat:     'GeoTIFF',
  maxPixels:      1e9
});

// 2000 Z500 anomaly (for comparison figure)
Export.image.toDrive({
  image:          z500_anom_2000.toFloat().clip(REGIONAL),
  description:    'z500_anom_2000_peak',
  folder:         DRIVE_FOLDER,
  fileNamePrefix: 'z500_anom_2000_peak',
  region:         REGIONAL,
  scale:          SCALE_M,
  crs:            'EPSG:4326',
  fileFormat:     'GeoTIFF',
  maxPixels:      1e9
});

// 2000 T2m anomaly
Export.image.toDrive({
  image:          t2m_anom_2000.toFloat().clip(REGIONAL),
  description:    't2m_anom_2000_peak',
  folder:         DRIVE_FOLDER,
  fileNamePrefix: 't2m_anom_2000_peak',
  region:         REGIONAL,
  scale:          SCALE_M,
  crs:            'EPSG:4326',
  fileFormat:     'GeoTIFF',
  maxPixels:      1e9
});

// JJA 2025 daily time series as CSV
Export.table.toDrive({
  collection:     ts_merged,
  description:    'jja2025_daily_anomaly_ts',
  folder:         DRIVE_FOLDER,
  fileNamePrefix: 'jja2025_daily_anomaly_ts',
  fileFormat:     'CSV'
});

// Climatology Z500 (for reference / offline plotting)
Export.image.toDrive({
  image:          z500_clim.toFloat().clip(REGIONAL),
  description:    'z500_clim_jja_1991_2020',
  folder:         DRIVE_FOLDER,
  fileNamePrefix: 'z500_clim_jja_1991_2020',
  region:         REGIONAL,
  scale:          SCALE_M,
  crs:            'EPSG:4326',
  fileFormat:     'GeoTIFF',
  maxPixels:      1e9
});

print('');
print('=== EXPORT TASKS SUBMITTED ===');
print('Go to Tasks tab and click Run on each task.');
print('Outputs will appear in Google Drive folder: ' + DRIVE_FOLDER);
print('');
print('Files:');
print('  z500_anom_2025_peak.tif    — Z500 anomaly during 2025 heatwave');
print('  t2m_anom_2025_peak.tif     — T2m anomaly during 2025 heatwave');
print('  z500_abs_2025_peak.tif     — Z500 absolute height 2025');
print('  z500_anom_2000_peak.tif    — Z500 anomaly during 2000 event');
print('  t2m_anom_2000_peak.tif     — T2m anomaly during 2000 event');
print('  jja2025_daily_anomaly_ts.csv — Daily Z500 + T2m anomaly Jul-Aug 2025');
print('  z500_clim_jja_1991_2020.tif  — JJA climatology for reference');

// ── NOTES FOR PAPER ──────────────────────────────────────────
// What to look for in the output:
//
// 1. BLOCKING RIDGE: A strong positive Z500 anomaly (+100 to +200m)
//    centred over or just north of Turkey indicates an anticyclonic
//    blocking pattern — the primary driver of extreme heat in this region.
//    The ridge suppresses convection, enhances subsidence warming,
//    and advects hot air from North Africa / Arabian Peninsula.
//
// 2. SPATIAL EXTENT: If the positive anomaly covers a broad region
//    (Balkans through Middle East), this confirms a synoptic-scale
//    event rather than a local anomaly.
//
// 3. 2025 vs 2000 COMPARISON: If both show positive Z500 anomalies
//    over Turkey, it confirms year 2000 was also a genuine blocking
//    event. If 2025 shows a larger anomaly despite similar circulation,
//    that directly demonstrates the thermodynamic enhancement from
//    climate change — same dynamics, higher temperatures.
//
// 4. T2m ANOMALY PATTERN: Should closely track the Z500 anomaly
//    spatially, confirming the circulation-temperature link.
//
// Key sentence for paper if blocking confirmed:
// "The 2025 heatwave was associated with a persistent anticyclonic
//  blocking pattern, with 500hPa geopotential height anomalies of
//  +[X]m over Turkey during [dates]. While similar blocking occurred
//  during the comparable 2000 event (+[Y]m), the thermodynamic
//  enhancement from anthropogenic warming resulted in surface
//  temperatures [Z]°C higher than would have occurred under
//  pre-industrial conditions."
