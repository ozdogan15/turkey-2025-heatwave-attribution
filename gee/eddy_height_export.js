/**** ============================================================================
 * Eddy geopotential height anomaly (zonal-mean removed) — Reviewer 1, minor #3
 * ============================================================================
 * Reviewer asked: show eddy geopotential height (Z minus its zonal mean) so the
 * wave/blocking structure is clearer, since part of the raw height rise is the
 * zonally symmetric thermodynamic expansion of the atmosphere under warming.
 *
 *     Z*(lon,lat,t) = Z(lon,lat,t) - [Z](lat,t)            [Z] = GLOBAL zonal mean
 *     Z*'(period)   = mean_period(Z*) - clim(Z*)           clim = 1991-2020 JJA
 *
 * CONSISTENT WITH THE PAPER (verified against submitted §2.5 / §3.5):
 *   Collection : NASA/GSFC/MERRA/slv/2   (MERRA-2 single-level diagnostics)
 *   Height band: H500 (500 hPa), H250 (250 hPa)   <-- named bands, no level sel.
 *   Climatology: 1991-2020 JJA
 *   Periods    : Pulse1 21-26 Jul 2025; Pulse2 28 Jul-13 Aug 2025; 2000 11-13 Jul
 *
 * Output: per-period, per-level GeoTIFFs of eddy height anomaly, exported to
 * Drive, ready to plot alongside Figure 7 (plot_figure7_vertical_structure.py).
 * ========================================================================== */

// ----------------------------- CONFIG ---------------------------------------
var COL = ee.ImageCollection('NASA/GSFC/MERRA/slv/2');

// Height bands in the slv product (metres). Verify once in the asset's band
// list; the paper's Z500 == this product's H500.
var LEVELS = { z500: 'H500', z250: 'H250' };

var CLIM_START = '1991-01-01', CLIM_END = '2020-12-31';

// Plot/export domain for the synoptic maps (wider than the Turkey box, to show
// the wave train). The zonal mean itself is GLOBAL and independent of this.
var DOMAIN = ee.Geometry.Rectangle([10, 25, 65, 60], null, false);  // lon,lat

var PERIODS = {
  '2000':   ['2000-07-11', '2000-07-13'],
  'pulse1': ['2025-07-21', '2025-07-26'],
  'pulse2': ['2025-07-28', '2025-08-13']
};

var EXPORT_SCALE = 55600;        // ~0.5 deg, near MERRA-2 native
var DRIVE_FOLDER = 'EDDY_HEIGHT';
var TEST_MODE = true;            // true: print sanity values; false: queue exports

// ----------------------------- helpers --------------------------------------
// GLOBAL zonal mean [Z](lat): mean over all longitudes at each latitude.
// A full-longitude boxcar at native resolution exceeds EE's 512-pixel kernel
// cap (721 px). We therefore reproject to a coarse ~1 deg global grid, where a
// horizontal boxcar spanning all longitudes is only ~361 px wide (< 512). The
// kernel is 1 pixel tall, so it averages along each latitude row = [Z](lat).
var ZM_PROJ = ee.Projection('EPSG:4326').atScale(100000);  // ~1 deg

function zonalMean(img) {
  var coarse = img.reproject(ZM_PROJ);
  var k = ee.Kernel.rectangle({
    xRadius: 180, yRadius: 0,   // width 361 px (~full longitude), 1 row tall
    units: 'pixels', normalize: true
  });
  return coarse.reduceNeighborhood({ reducer: ee.Reducer.mean(), kernel: k })
               .rename(img.bandNames());
}

// NOTE on ordering: the zonal mean is a linear operator and commutes with
// time-averaging, so  eddy(mean over time) == mean over time of eddy.
// We therefore take the TIME MEAN FIRST (collapsing hundreds of images to one),
// then apply zonalMean ONCE. This keeps the kernel/reproject off the per-image
// path and avoids the interactive timeout.

// Eddy of a single (already time-averaged) height field
function eddyOf(z) {
  return z.subtract(zonalMean(z)).rename('eddy');
}

// Climatological eddy field (1991-2020 JJA), one level
function climEddy(band) {
  var meanZ = COL.filterDate(CLIM_START, CLIM_END)
                 .filter(ee.Filter.calendarRange(6, 8, 'month'))
                 .select(band).mean();          // time mean first
  return eddyOf(meanZ);                          // zonal eddy once
}

// Period-mean eddy anomaly for one period and level
function eddyAnom(startDate, endDate, band, clim) {
  var meanZ = COL.filterDate(startDate, ee.Date(endDate).advance(1, 'day'))
                 .select(band).mean();           // time mean first
  return eddyOf(meanZ).subtract(clim).rename('eddy_anom');
}

// ----------------------------- run ------------------------------------------
var clim = {};
Object.keys(LEVELS).forEach(function (lk) { clim[lk] = climEddy(LEVELS[lk]); });

Object.keys(PERIODS).forEach(function (pk) {
  var dr = PERIODS[pk];
  Object.keys(LEVELS).forEach(function (lk) {
    var anom = eddyAnom(dr[0], dr[1], LEVELS[lk], clim[lk]).clip(DOMAIN);

    if (TEST_MODE) {
      // cheap readout over the Turkey box (34-43N, 25-46E) at coarse scale
      var dm = anom.reduceRegion({
        reducer: ee.Reducer.mean(),
        geometry: ee.Geometry.Rectangle([25, 34, 46, 43], null, false),
        scale: 100000, maxPixels: 1e10, bestEffort: true
      }).get('eddy_anom');
      print(pk + ' ' + lk + ' eddy-anom Turkey-box mean (m):', dm);
    } else {
      Export.image.toDrive({
        image: anom,
        description: 'eddy_' + lk + '_anom_' + pk,
        fileNamePrefix: 'eddy_' + lk + '_anom_' + pk,
        folder: DRIVE_FOLDER,
        region: DOMAIN, scale: EXPORT_SCALE, crs: 'EPSG:4326', maxPixels: 1e12
      });
    }
  });
});

print(TEST_MODE
  ? 'TEST_MODE: check eddy domain means are physical (tens of metres, sign ' +
    'matching the ridge), then set TEST_MODE=false to queue exports.'
  : 'Queued eddy-height exports to Drive/' + DRIVE_FOLDER + '.');
