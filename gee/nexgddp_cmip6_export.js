/**** ============================================================================
 * NEX-GDDP-CMIP6 -> Turkey regional TX3d + model GMST covariate
 * ============================================================================
 * For each CMIP6 model this script produces an annual table:
 *      model , scenario , year , tx3d , gmst
 *   - tx3d = Turkey area-mean of the annual JJA maximum 3-day running mean of
 *            daily tasmax (deg C)  -- the model analogue of the paper's index
 *   - gmst = model global area-weighted annual-mean near-surface air temp (deg C)
 *            -- the covariate for the non-stationary GEV (same role as observed GMST)
 *
 * Output: one CSV per model to Drive (folder CMIP6_TURKEY), columns
 *   model, scenario, year, tx3d, gmst  -- the exact format the GEV fitter reads.
 *
 * SCOPE / LIMITATIONS (important):
 *   - NEX-GDDP has only historical + ssp245 + ssp585 (NO hist-nat), and starts
 *     in 1950. So this validates the SENSITIVITY alpha (slope dTX3d/dGMST, which
 *     is baseline-independent) and provides FUTURE PROJECTIONS for Section 5.4.
 *     It does NOT provide a pre-industrial (1850-1900) or natural-forcing
 *     counterfactual -> do not compute a pre-industrial PR from this dataset.
 *   - NEX-GDDP is bias-corrected (quantile mapping) toward an observational
 *     reference, so models are "consistent with", not fully independent of, obs.
 * ========================================================================== */

// ------------------------------ CONFIG --------------------------------------
var COL = ee.ImageCollection('NASA/GDDP-CMIP6');

// Turkey land polygon (matches the station-network footprint far better than a
// bbox; excludes sea pixels that would bias the regional mean).
var REGION = ee.FeatureCollection('FAO/GAUL/2015/level0')
               .filter(ee.Filter.eq('ADM0_NAME', 'Turkey'))
               .geometry();

// Future scenario to append after the historical period.
var FUT_SCENARIO = 'ssp245';        // <-- change to 'ssp585' for the high scenario
var YEAR_START   = 1950;
var YEAR_END     = 2100;
var HIST_SPLIT   = 2014;             // <=2014 -> historical, >=2015 -> FUT_SCENARIO

var TX3D_SCALE   = 27830;            // native NEX-GDDP pixel size (m)
var GMST_SCALE   = 250000;           // coarse global mean is fine & cheap (m)
var BAND_WIDTH   = 5;                // deg-lat bands for the area-weighted GMST
var WORLD        = ee.Geometry.Rectangle([-180, -90, 180, 90], null, false);

// Models with daily tasmax for historical + ssp245/ssp585.
// (Excluded: CESM2, CESM2-WACCM, IITM-ESM -> no tasmax; GFDL-CM4 -> needs a
//  grid_label filter, use GFDL-ESM4 instead.) Trim or extend as you like.
var MODELS = [
  'ACCESS-CM2', 'ACCESS-ESM1-5', 'BCC-CSM2-MR', 'CanESM5', 'CMCC-ESM2',
  'CNRM-CM6-1', 'EC-Earth3', 'FGOALS-g3', 'GFDL-ESM4', 'INM-CM5-0',
  'IPSL-CM6A-LR', 'MIROC6', 'MPI-ESM1-2-HR', 'MRI-ESM2-0', 'NorESM2-MM',
  'UKESM1-0-LL'
  // additional options: 'CNRM-ESM2-1','EC-Earth3-Veg-LR','KACE-1-0-G','MPI-ESM1-2-LR'
];

// Run one model to the Console/Map first (true), then set false to queue the
// full set of export tasks.
var TEST_MODE  = true;
var TEST_MODEL = 'MPI-ESM1-2-HR';
var TEST_YEARS = [1955, 1985, 2015, 2050, 2095];

// ------------------------------ HELPERS -------------------------------------
function scenarioForYear(year) {
  return ee.String(ee.Algorithms.If(ee.Number(year).lte(HIST_SPLIT),
                                     'historical', FUT_SCENARIO));
}

// Turkey area-mean of the annual JJA max of the 3-day running mean of tasmax.
function tx3dForYear(model, year) {
  var scen = scenarioForYear(year);
  var jja = COL.filter(ee.Filter.eq('model', model))
               .filter(ee.Filter.eq('scenario', scen))
               .filter(ee.Filter.eq('year', year))
               .filter(ee.Filter.gte('month', 6))
               .filter(ee.Filter.lte('month', 8))
               .select('tasmax')
               .sort('system:time_start');
  var n    = jja.size();
  var imgs = jja.toList(n);

  // interior 3-day centred means (edges dropped; the seasonal max is ~never on
  // Jun 1 / Aug 31, so this matches min_periods=3 at the boundaries)
  var run = ee.ImageCollection(ee.List.sequence(1, n.subtract(2)).map(function (i) {
    i = ee.Number(i);
    var a = ee.Image(imgs.get(i.subtract(1)));
    var b = ee.Image(imgs.get(i));
    var c = ee.Image(imgs.get(i.add(1)));
    return a.add(b).add(c).divide(3);
  }));

  var tx3dPix = run.max().subtract(273.15);          // per-pixel TX3d in deg C
  return tx3dPix.reduceRegion({
    reducer: ee.Reducer.mean(), geometry: REGION,
    scale: TX3D_SCALE, maxPixels: 1e9, bestEffort: true
  }).get('tasmax');
}

// Model global area-weighted annual-mean tas (deg C), computed from explicit
// latitude-band rectangles (no pixelArea / pixelLonLat weight images, which
// weighted the globe backwards). Each narrow band's plain mean is ~its true
// zonal mean; bands are combined with analytic cos(band-centre) area weights.
function gmstForYear(model, year) {
  var scen = scenarioForYear(year);
  var annual = COL.filter(ee.Filter.eq('model', model))
                  .filter(ee.Filter.eq('scenario', scen))
                  .filter(ee.Filter.eq('year', year))
                  .select('tas').mean().subtract(273.15);
  var edges = ee.List.sequence(-90, 90 - BAND_WIDTH, BAND_WIDTH);
  var feats = ee.FeatureCollection(edges.map(function (s) {
    s = ee.Number(s);
    var band = ee.Geometry.Rectangle([-180, s, 180, s.add(BAND_WIDTH)], null, false);
    var mean = ee.Dictionary(annual.reduceRegion({
      reducer: ee.Reducer.mean(), geometry: band, scale: GMST_SCALE,
      maxPixels: 1e13, bestEffort: true })).get('tas');
    var w = s.add(BAND_WIDTH / 2).multiply(Math.PI / 180).cos();  // cos(centre)
    return ee.Feature(null, { mean: mean, w: w });
  })).filter(ee.Filter.notNull(['mean']));
  var wsum  = feats.aggregate_sum('w');
  var twsum = feats.map(function (f) {
    return f.set('tw', ee.Number(f.get('mean')).multiply(ee.Number(f.get('w'))));
  }).aggregate_sum('tw');
  return ee.Number(twsum).divide(wsum);
}

// Diagnostic: print the latitudinal profile (to confirm the field is warm at the
// equator and cold at the poles) plus the final zonal GMST. Target GMST ~14 C.
function diagnoseGmst(model, year) {
  var annual = COL.filter(ee.Filter.eq('model', model))
                  .filter(ee.Filter.eq('scenario', scenarioForYear(year)))
                  .filter(ee.Filter.eq('year', year))
                  .select('tas').mean().subtract(273.15);
  function bandMean(s, n) {
    return annual.reduceRegion({
      reducer: ee.Reducer.mean(),
      geometry: ee.Geometry.Rectangle([-180, s, 180, n], null, false),
      scale: GMST_SCALE, maxPixels: 1e13, bestEffort: true }).get('tas');
  }
  print('--- GMST diagnostics ' + model + ' ' + year + ' (target ~14 C) ---');
  print('tropics  (-23..23) mean, expect ~24-26:', bandMean(-23, 23));
  print('NH midlat (30..60) mean, expect ~5-12 :', bandMean(30, 60));
  print('Arctic    (60..90) mean, expect ~ -15..-25:', bandMean(60, 90));
  print('Antarctic(-90..-60) mean, expect ~ -30..-45:', bandMean(-90, -60));
  print('(6) zonal cos-weighted GMST (used by export):', gmstForYear(model, year));
}

function yearFeature(model, year) {
  year = ee.Number(year);
  return ee.Feature(null, {
    model:    model,
    scenario: scenarioForYear(year),
    year:     year,
    tx3d:     tx3dForYear(model, year),
    gmst:     gmstForYear(model, year)
  });
}

function modelTable(model) {
  var years = ee.List.sequence(YEAR_START, YEAR_END);
  return ee.FeatureCollection(years.map(function (y) {
    return yearFeature(model, y);
  }));
}

// ------------------------------ RUN -----------------------------------------
if (TEST_MODE) {
  // Quick sanity check on one model / a few years -> Console + Map.
  print('TEST_MODE — verify values look physical before the full run.');
  print('Turkey region area (km^2):',
        REGION.area(1e4).divide(1e6));
  diagnoseGmst(TEST_MODEL, 2010);                 // <-- confirms which GMST method = ~14 C
  var testFc = ee.FeatureCollection(
    TEST_YEARS.map(function (y) { return yearFeature(TEST_MODEL, y); }));
  print(TEST_MODEL + ' sample (tx3d ~35-45 C, gmst ~13-18 C expected):', testFc);

  // Visual check: 2015 TX3d field over Turkey
  var demo = tx3dPixImage(TEST_MODEL, 2015);
  Map.centerObject(REGION, 5);
  Map.addLayer(demo.clip(REGION),
    {min: 33, max: 46, palette: ['ffffb2','fecc5c','fd8d3c','f03b20','bd0026']},
    TEST_MODEL + ' 2015 TX3d (C)');
  Map.addLayer(REGION, {color: '333333'}, 'Turkey', false);

} else {
  // Queue one export task per model (each = YEAR_END-YEAR_START+1 rows).
  MODELS.forEach(function (model) {
    Export.table.toDrive({
      collection:     modelTable(model),
      description:    'cmip6_tx3d_' + model.replace(/[^A-Za-z0-9]/g, '_'),
      folder:         'CMIP6_TURKEY',
      fileNamePrefix: 'cmip6_tx3d_' + model.replace(/[^A-Za-z0-9]/g, '_') +
                      '_' + FUT_SCENARIO,
      fileFormat:     'CSV',
      selectors:      ['model', 'scenario', 'year', 'tx3d', 'gmst']
    });
  });
  print(MODELS.length + ' export tasks queued — open the Tasks tab and Run them.');
}

// helper used only for the TEST_MODE map layer
function tx3dPixImage(model, year) {
  var jja = COL.filter(ee.Filter.eq('model', model))
               .filter(ee.Filter.eq('scenario', scenarioForYear(year)))
               .filter(ee.Filter.eq('year', year))
               .filter(ee.Filter.gte('month', 6))
               .filter(ee.Filter.lte('month', 8))
               .select('tasmax').sort('system:time_start');
  var n = jja.size(); var imgs = jja.toList(n);
  var run = ee.ImageCollection(ee.List.sequence(1, n.subtract(2)).map(function (i) {
    i = ee.Number(i);
    return ee.Image(imgs.get(i.subtract(1)))
             .add(ee.Image(imgs.get(i)))
             .add(ee.Image(imgs.get(i.add(1)))).divide(3);
  }));
  return run.max().subtract(273.15).rename('tx3d');
}
