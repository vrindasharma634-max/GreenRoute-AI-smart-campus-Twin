/**
 * GreenRoute AI - Shared API Client, Sparklines, Gauges & Count-Up Helpers
 */

window.GreenRoute = window.GreenRoute || {
  roads: [],
  nodes: [],
  parkingAreas: [],
  topology: null,
  charts: {},
  lastXaiRequest: null,
};

async function apiRequest(url, options = {}) {
  const opts = {
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  };
  const res = await fetch(url, opts);
  if (res.status === 401) {
    window.location.href = '/login';
    throw new Error('Session expired');
  }
  const ct = res.headers.get('content-type') || '';
  const data = ct.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) {
    throw new Error((data && data.error) || `Request failed (${res.status})`);
  }
  return data;
}

function showToast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

function showConfirm(title, message) {
  return new Promise((resolve) => {
    const modal = document.getElementById('confirmModal');
    document.getElementById('confirmTitle').textContent = title;
    document.getElementById('confirmMessage').textContent = message;
    modal.classList.remove('hidden');

    const okBtn = document.getElementById('confirmOkBtn');
    const cancelBtn = document.getElementById('confirmCancelBtn');
    const cleanup = (ok) => {
      modal.classList.add('hidden');
      okBtn.removeEventListener('click', onOk);
      cancelBtn.removeEventListener('click', onCancel);
      resolve(ok);
    };
    const onOk = () => cleanup(true);
    const onCancel = () => cleanup(false);
    okBtn.addEventListener('click', onOk);
    cancelBtn.addEventListener('click', onCancel);
  });
}

function badgeClassForLevel(level) {
  const v = String(level || '').toLowerCase();
  if (v.includes('severe') || v.includes('critical') || v.includes('full')) return 'badge-severe';
  if (v.includes('high') || v.includes('filling')) return 'badge-high';
  if (v.includes('medium') || v.includes('moderate')) return 'badge-medium';
  if (v.includes('low') || v.includes('ample') || v.includes('optimal') || v.includes('normal')) return 'badge-low';
  return 'badge-neutral';
}

function colorForScore(score) {
  if (score >= 74) return '#E55353';
  if (score >= 52) return '#F97316';
  if (score >= 32) return '#F5A623';
  return '#17A673';
}

function renderChart(canvasId, config) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return null;
  if (window.GreenRoute.charts[canvasId]) {
    window.GreenRoute.charts[canvasId].destroy();
  }
  const inst = new Chart(ctx, config);
  window.GreenRoute.charts[canvasId] = inst;
  return inst;
}

function renderGaugeChart(canvasId, value, color) {
  const clamped = Math.max(0, Math.min(100, Number(value) || 0));
  return renderChart(canvasId, {
    type: 'doughnut',
    data: {
      datasets: [
        {
          data: [clamped, 100 - clamped],
          backgroundColor: [color, '#E6ECE7'],
          borderWidth: 0,
          circumference: 180,
          rotation: -90,
          cutout: '76%',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      animation: { duration: 550 },
    },
  });
}

function renderSparklineSVG(containerId, values, strokeColor = '#17A673') {
  const el = document.getElementById(containerId);
  if (!el || !values || !values.length) return;
  const w = 140;
  const h = 28;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const pts = values.map((v, i) => {
    const x = (i / Math.max(1, values.length - 1)) * w;
    const y = h - 3 - ((v - min) / span) * (h - 6);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const areaPts = `0,${h} ${pts.join(' ')} ${w},${h}`;
  el.innerHTML = `
    <svg class="sparkline-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      <polygon points="${areaPts}" fill="${strokeColor}" fill-opacity="0.14"></polygon>
      <polyline points="${pts.join(' ')}" fill="none" stroke="${strokeColor}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></polyline>
    </svg>
  `;
}

function animateNumber(elId, targetVal, suffix = '', decimals = 0) {
  const el = document.getElementById(elId);
  if (!el) return;
  const target = Number(targetVal);
  if (Number.isNaN(target)) {
    el.textContent = `${targetVal}${suffix}`;
    return;
  }
  const start = 0;
  const duration = 420;
  const t0 = performance.now();
  function step(now) {
    const p = Math.min(1, (now - t0) / duration);
    const eased = 1 - Math.pow(1 - p, 3);
    const cur = start + (target - start) * eased;
    el.textContent = `${cur.toFixed(decimals)}${suffix}`;
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function recenterAllMaps(center) {
  if (!Array.isArray(center) || center.length < 2) return;
  Object.entries(window.GreenRoute.mapEngines || {}).forEach(([key, eng]) => {
    if (eng && typeof eng.setView === 'function') {
      eng.setView(center, key === 'dashPreviewMap' ? 15 : 16);
    }
  });
}

async function _resolvePlaceWithGoogleOrServer(query) {
  // 1. Try browser Google Maps Geocoder first
  if (window.google && window.google.maps && window.google.maps.Geocoder) {
    const gmLoc = await new Promise((resolve) => {
      try {
        const geocoder = new window.google.maps.Geocoder();
        geocoder.geocode({ address: query }, (results, status) => {
          if (status === 'OK' && results && results[0]) {
            const loc = results[0].geometry.location;
            resolve({
              name: results[0].formatted_address || query,
              lat: loc.lat(),
              lng: loc.lng(),
              source: 'google_js_geocoder',
            });
          } else {
            resolve(null);
          }
        });
      } catch (_) {
        resolve(null);
      }
    });
    if (gmLoc) return gmLoc;
  }

  // 2. Fallback to backend /api/campus/geocode (Google REST + OpenStreetMap Nominatim)
  return await apiRequest(`/api/campus/geocode?q=${encodeURIComponent(query)}`);
}

async function _discoverNearbyCampusPOIs(lat, lng) {
  if (!window.google || !window.google.maps || !window.google.maps.places || !window.google.maps.places.PlacesService) {
    return [];
  }
  return await new Promise((resolve) => {
    try {
      const dummy = document.createElement('div');
      const svc = new window.google.maps.places.PlacesService(dummy);
      svc.nearbySearch(
        {
          location: new window.google.maps.LatLng(lat, lng),
          radius: 900,
          keyword: 'university library hostel cafeteria auditorium gate campus',
        },
        (results, status) => {
          if (status === window.google.maps.places.PlacesServiceStatus.OK && Array.isArray(results)) {
            resolve(
              results.slice(0, 10).map((p) => ({
                name: p.name,
                lat: p.geometry.location.lat(),
                lng: p.geometry.location.lng(),
              }))
            );
          } else {
            resolve([]);
          }
        }
      );
    } catch (_) {
      resolve([]);
    }
  });
}

async function snapRoadsWithGoogleDirections(roads, topology) {
  if (!topology || topology.has_snapped_streets) return;
  if (!window.google || !window.google.maps || !window.google.maps.DirectionsService) return;
  const campusKey = `${topology.campus_name}|${topology.center.join(',')}`;
  if (window.GreenRoute.snappingCampusKey === campusKey) return;
  window.GreenRoute.snappingCampusKey = campusKey;

  const svc = new window.google.maps.DirectionsService();
  const snapped = {};

  for (let i = 0; i < roads.length; i++) {
    const r = roads[i];
    if (!r.coordinates || r.coordinates.length < 2) continue;
    const orig = r.coordinates[0];
    const dest = r.coordinates[r.coordinates.length - 1];
    const pathPts = await new Promise((resolve) => {
      svc.route(
        {
          origin: { lat: orig[0], lng: orig[1] },
          destination: { lat: dest[0], lng: dest[1] },
          travelMode: window.google.maps.TravelMode.WALKING,
        },
        (res, status) => {
          if (status === 'OK' && res && res.routes && res.routes[0] && res.routes[0].overview_path) {
            resolve(res.routes[0].overview_path.map((pt) => [Number(pt.lat().toFixed(6)), Number(pt.lng().toFixed(6))]));
          } else {
            resolve(null);
          }
        }
      );
    });
    if (pathPts && pathPts.length >= 2) {
      snapped[r.road_id] = pathPts;
    } else if (i === 0) {
      // Stop immediately if Directions API is not enabled on the key
      return;
    }
    await new Promise((res) => setTimeout(res, 75));
  }

  if (Object.keys(snapped).length > 0) {
    try {
      await apiRequest('/api/campus/context', {
        method: 'POST',
        body: JSON.stringify({ snapped_polylines: snapped }),
      });
      if (typeof loadDashboard === 'function') loadDashboard(true);
      if (typeof loadDigitalTwin === 'function' && document.getElementById('view-digital-twin')?.classList.contains('active')) {
        loadDigitalTwin();
      }
    } catch (_) {
      // Silent ignore
    }
  }
}

async function relocateLiveCampus(query, presetCoords = null) {
  try {
    showToast(`Locating "${query}"...`, 'info');
    const geo = presetCoords
      ? { name: query, lat: presetCoords.lat, lng: presetCoords.lng }
      : await _resolvePlaceWithGoogleOrServer(query);

    const pois = await _discoverNearbyCampusPOIs(geo.lat, geo.lng);
    const res = await apiRequest('/api/campus/context', {
      method: 'POST',
      body: JSON.stringify({
        campus_name: geo.name,
        lat: geo.lat,
        lng: geo.lng,
        discovered_places: pois,
      }),
    });

    window.GreenRoute.topology = res.topology;
    window.GreenRoute.snappingCampusKey = null;
    recenterAllMaps(res.topology.center);
    if (typeof loadDashboard === 'function') await loadDashboard(false);
    if (typeof loadDigitalTwin === 'function' && document.getElementById('view-digital-twin')?.classList.contains('active')) {
      await loadDigitalTwin();
    }
    showToast(`Live Campus Twin relocated to ${geo.name}`, 'success');
  } catch (err) {
    showToast(err.message || 'Could not relocate campus.', 'error');
  }
}

async function resetLiveCampus() {
  try {
    const res = await apiRequest('/api/campus/context', {
      method: 'POST',
      body: JSON.stringify({ reset: true }),
    });
    window.GreenRoute.topology = res.topology;
    window.GreenRoute.snappingCampusKey = null;
    recenterAllMaps(res.topology.center);
    if (typeof loadDashboard === 'function') await loadDashboard(false);
    showToast('Reset to Demonstration Campus Network.', 'info');
  } catch (err) {
    showToast(err.message, 'error');
  }
}
