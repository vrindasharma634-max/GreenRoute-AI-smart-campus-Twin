/**
 * GreenRoute AI - Interactive Campus Mobility Digital Twin (Native Google Maps + OSM)
 */

let twinMap = null;
let twinDataCache = null;
let twinAnimTimer = null;
let twinAnimPhase = 0;
let twinLiveSyncTimer = null;
let twinHourOverridden = false;
let twinUserCoords = null;

function initDigitalTwinMap() {
  const el = document.getElementById('digitalTwinMap');
  if (!el) return;
  const center = (window.GreenRoute.topology && window.GreenRoute.topology.center) || [28.5455, 77.1925];

  if (!twinMap) {
    const bm = document.getElementById('twinBasemapSelect')?.value || 'traffic';
    twinMap = new CampusMapEngine('digitalTwinMap', { center, zoom: 16, mode: bm });
  } else {
    twinMap.setView(center, twinMap.zoom || 16);
  }
  setTimeout(() => twinMap.invalidateSize(), 150);
}

async function loadDigitalTwin() {
  initDigitalTwinMap();
  const slider = document.getElementById('twinHourSlider');
  const scenario = document.getElementById('twinScenarioSelect').value;
  const hourQuery = twinHourOverridden ? `&hour=${encodeURIComponent(slider.value)}` : '';

  try {
    const data = await apiRequest(`/api/campus/digital-twin?scenario=${encodeURIComponent(scenario)}${hourQuery}`);
    twinDataCache = data;
    window.GreenRoute.topology = data.topology;
    if (!twinHourOverridden && data.hour != null) {
      slider.value = Math.max(7, Math.min(21, data.hour));
    }
    document.getElementById('twinHourLabel').textContent = twinHourOverridden
      ? `${String(slider.value).padStart(2, '0')}:00`
      : `LIVE (${String(data.hour).padStart(2, '0')}:00)`;
    const tt = data.timetable || {};
    document.getElementById('twinClassesLabel').textContent =
      `${tt.active_classes || 0} active classes • ${tt.students_moving || 0} moving`;

    drawDigitalTwinLayers();
    if (typeof snapRoadsWithGoogleDirections === 'function') {
      snapRoadsWithGoogleDirections(data.roads, data.topology);
    }
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function _isLayerActive(name) {
  const cb = document.querySelector(`#twinLayerChips input[data-layer="${name}"]`);
  return cb ? cb.checked : false;
}

function drawDigitalTwinLayers() {
  if (!twinMap || !twinDataCache) return;
  const data = twinDataCache;

  twinMap.clearLayer('crowd');
  twinMap.clearLayer('disruptions');
  twinMap.clearLayer('buildings');
  twinMap.clearLayer('parking');
  twinMap.clearLayer('shuttles');

  const showCrowd = _isLayerActive('crowd');
  const showRisk = _isLayerActive('risk');
  const showDis = _isLayerActive('disruptions');

  if (showCrowd || showRisk) {
    (data.roads || []).forEach((r) => {
      const st = r.current_state || {};
      const dis = r.active_disruption;
      const isBlocked = dis && ['Blocked', 'Under Maintenance', 'Temporarily Closed'].includes(dis.disruption_type);
      const score = showRisk ? st.risk_score : st.congestion_score;
      const color = isBlocked && showDis ? '#E55353' : colorForScore(score);
      const isWalkway = r.pathway_mode === 'pedestrian_walkway';

      twinMap.addPolyline('crowd', r.coordinates, {
        color,
        weight: isBlocked ? 7 : isWalkway ? 5 : 6,
        dashed: isBlocked || isWalkway,
        opacity: 0.9,
        tooltip:
          `<strong>${escapeHtml(r.road_name)}</strong> (${escapeHtml(r.pathway_mode.replace('_', ' '))})<br/>` +
          `Crowd: ${escapeHtml(r.crowd_forecast?.crowd_level || 'Moderate')} (${r.crowd_forecast?.expected_pedestrian_demand || 0} peds)<br/>` +
          `Risk: ${escapeHtml(st.risk_level)} • ${r.has_stairs ? 'Has Stairs' : 'Step-Free Ramp'}`,
        onClick: () => inspectTwinEntity('road', r),
      });
    });
  }

  if (showDis) {
    (data.roads || []).forEach((r) => {
      if (!r.active_disruption) return;
      const midLat = (r.coordinates[0][0] + r.coordinates[1][0]) / 2;
      const midLng = (r.coordinates[0][1] + r.coordinates[1][1]) / 2;
      twinMap.addCircleMarker('disruptions', [midLat, midLng], {
        radius: 8,
        fillColor: '#E55353',
        strokeColor: '#FFFFFF',
        strokeWeight: 2,
        fillOpacity: 1,
        zIndex: 35,
        tooltip: `Disruption: ${escapeHtml(r.active_disruption.disruption_type)} on ${escapeHtml(r.road_name)}`,
      });
    });
  }

  if (_isLayerActive('buildings')) {
    (data.buildings || []).forEach((b) => {
      twinMap.addCircleMarker('buildings', [b.lat, b.lng], {
        radius: 9,
        fillColor: '#123C32',
        strokeColor: '#B7F7D4',
        strokeWeight: 2.5,
        fillOpacity: 0.95,
        zIndex: 25,
        tooltip: `<strong>${escapeHtml(b.name)}</strong><br/>${b.category} • ${b.occupancy_pct}% occupied`,
        onClick: () => inspectTwinEntity('building', b),
      });
    });
  }

  if (_isLayerActive('parking')) {
    (data.parking || []).forEach((p) => {
      const pColor = p.occupancy_pct >= 85 ? '#E55353' : p.occupancy_pct >= 65 ? '#F5A623' : '#17A673';
      twinMap.addCircleMarker('parking', [p.lat, p.lng], {
        radius: 7,
        fillColor: pColor,
        strokeColor: '#FFFFFF',
        strokeWeight: 2,
        fillOpacity: 0.95,
        zIndex: 25,
        tooltip: `Parking: ${escapeHtml(p.area_name)} (${p.occupancy_pct}% full)`,
        onClick: () => inspectTwinEntity('parking', p),
      });
    });
  }

  if (_isLayerActive('shuttles')) {
    (data.shuttle_routes || []).forEach((sr) => {
      const coords = sr.stops.map((nid) => {
        const n = (data.topology.nodes || []).find((x) => x.node_id === nid);
        return n ? [n.lat, n.lng] : null;
      }).filter(Boolean);
      if (coords.length > 1) {
        twinMap.addPolyline('shuttles', coords, {
          color: sr.color,
          weight: 3.5,
          dashed: true,
          opacity: 0.78,
          zIndex: 15,
        });
      }
    });
  }

  if (twinUserCoords) {
    twinMap.clearLayer('gps');
    twinMap.addCircleMarker('gps', twinUserCoords, {
      radius: 8,
      fillColor: '#2563EB',
      strokeColor: '#FFFFFF',
      strokeWeight: 2.5,
      fillOpacity: 1,
      zIndex: 45,
      popupHtml: '<strong>Your Live GPS Position</strong>',
    });
  }
}

function inspectTwinEntity(kind, item) {
  const box = document.getElementById('twinInspectorBody');
  if (kind === 'building') {
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong style="font-size:13.5px;">${escapeHtml(item.name)}</strong>
        <span class="badge badge-low">${escapeHtml(item.category)}</span>
      </div>
      <div class="form-grid" style="gap:8px;margin-bottom:8px;">
        <div style="background:var(--bg-canvas);padding:6px;border-radius:6px;"><div class="muted-xs">Occupancy</div><strong>${item.simulated_occupancy} / ${item.capacity}</strong></div>
        <div style="background:var(--bg-canvas);padding:6px;border-radius:6px;"><div class="muted-xs">Enrolled</div><strong>${item.enrolled_students}</strong></div>
      </div>
      <div class="muted-xs">Accessibility: <strong>${item.wheelchair_accessible ? 'Wheelchair Ramp Available' : 'Limited'}</strong></div>
    `;
  } else if (kind === 'parking') {
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong>${escapeHtml(item.area_name)}</strong>
        <span class="badge ${badgeClassForLevel(item.parking_status)}">${escapeHtml(item.parking_status)}</span>
      </div>
      <div class="muted-xs">Occupied: <strong>${item.occupied_spaces} / ${item.total_spaces}</strong> (${item.occupancy_pct}%)</div>
    `;
  } else {
    const st = item.current_state || {};
    const dis = item.active_disruption;
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong>${escapeHtml(item.road_name)}</strong>
        <span class="badge ${badgeClassForLevel(item.crowd_forecast?.crowd_level || st.traffic_level)}">${escapeHtml(item.crowd_forecast?.crowd_level || st.traffic_level)}</span>
      </div>
      <div class="muted-xs" style="margin-bottom:6px;">${escapeHtml(item.pathway_mode.replace('_', ' '))} • ${item.has_stairs ? 'Has Stairs' : 'Step-Free Ramp'}</div>
      ${dis ? `<div class="alert alert-danger" style="padding:6px 8px;margin-bottom:6px;"><strong>${escapeHtml(dis.disruption_type)}:</strong> ${escapeHtml(dis.reason)}</div>` : ''}
      <div class="form-grid" style="gap:8px;">
        <div style="background:var(--bg-canvas);padding:6px;border-radius:6px;"><div class="muted-xs">Ped Demand</div><strong>${item.crowd_forecast?.expected_pedestrian_demand || st.pedestrian_count}</strong></div>
        <div style="background:var(--bg-canvas);padding:6px;border-radius:6px;"><div class="muted-xs">Risk Score</div><strong>${st.risk_score} / 100</strong></div>
      </div>
    `;
  }
}

function _interpPolyline(coords, t) {
  if (!coords || coords.length === 0) return [0, 0];
  if (coords.length === 1) return coords[0];
  const segCount = coords.length - 1;
  const scaled = Math.min(segCount - 0.0001, Math.max(0, t * segCount));
  const idx = Math.floor(scaled);
  const localT = scaled - idx;
  const p0 = coords[idx];
  const p1 = coords[idx + 1];
  return [p0[0] + (p1[0] - p0[0]) * localT, p0[1] + (p1[1] - p0[1]) * localT];
}

function toggleTwinAnimation() {
  const btn = document.getElementById('twinAnimateBtn');
  if (twinAnimTimer) {
    clearInterval(twinAnimTimer);
    twinAnimTimer = null;
    if (twinMap) twinMap.clearLayer('animation');
    btn.textContent = 'Play Flow Sim';
    return;
  }
  btn.textContent = 'Pause Flow Sim';
  twinAnimTimer = setInterval(() => {
    if (!twinDataCache || !twinMap) return;
    twinAnimPhase = (twinAnimPhase + 0.07) % 1;
    twinMap.clearLayer('animation');
    (twinDataCache.roads || []).forEach((r, idx) => {
      if (r.active_disruption && ['Blocked', 'Temporarily Closed'].includes(r.active_disruption.disruption_type)) return;
      const t = (twinAnimPhase + idx * 0.17) % 1;
      const pt = _interpPolyline(r.coordinates, t);
      twinMap.addCircleMarker('animation', pt, {
        radius: 4.5,
        fillColor: '#B7F7D4',
        strokeColor: '#123C32',
        strokeWeight: 1.5,
        fillOpacity: 0.95,
        zIndex: 40,
      });
    });
  }, 180);
}

function toggleTwinLiveSync() {
  const btn = document.getElementById('twinLiveSyncBtn');
  if (twinLiveSyncTimer) {
    clearInterval(twinLiveSyncTimer);
    twinLiveSyncTimer = null;
    btn.className = 'btn btn-secondary btn-sm';
    btn.textContent = 'Live Sync: Off';
    return;
  }
  twinHourOverridden = false;
  btn.className = 'btn btn-emerald btn-sm';
  btn.textContent = 'Live Sync: On (10s)';
  loadDigitalTwin();
  twinLiveSyncTimer = setInterval(loadDigitalTwin, 10000);
}

function locateOnDigitalTwin() {
  if (!navigator.geolocation) {
    showToast('Geolocation not supported by browser.', 'error');
    return;
  }
  navigator.geolocation.getCurrentPosition(
    async (pos) => {
      const lat = pos.coords.latitude;
      const lng = pos.coords.longitude;
      twinUserCoords = [lat, lng];
      await relocateLiveCampus('My Live Campus (GPS)', { lat, lng });
      drawDigitalTwinLayers();
    },
    (err) => {
      showToast(`Location unavailable: ${err.message}`, 'error');
    },
    { enableHighAccuracy: true, timeout: 8000 }
  );
}

function initDigitalTwinControls() {
  document.getElementById('twinHourSlider').addEventListener('input', () => {
    twinHourOverridden = true;
    loadDigitalTwin();
  });
  document.getElementById('twinScenarioSelect').addEventListener('change', loadDigitalTwin);
  document.getElementById('twinAnimateBtn').addEventListener('click', toggleTwinAnimation);

  const twinBm = document.getElementById('twinBasemapSelect');
  if (twinBm) {
    twinBm.addEventListener('change', () => {
      if (twinMap) twinMap.setMode(twinBm.value);
    });
  }
  const liveBtn = document.getElementById('twinLiveSyncBtn');
  if (liveBtn) liveBtn.addEventListener('click', toggleTwinLiveSync);
  const locBtn = document.getElementById('twinLocateBtn');
  if (locBtn) locBtn.addEventListener('click', locateOnDigitalTwin);

  document.querySelectorAll('#twinLayerChips .layer-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const cb = chip.querySelector('input');
      cb.checked = !cb.checked;
      chip.classList.toggle('active', cb.checked);
      drawDigitalTwinLayers();
    });
  });
}
