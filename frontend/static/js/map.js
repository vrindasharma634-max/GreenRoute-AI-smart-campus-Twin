/**
 * GreenRoute AI - Overview Hero Preview & Interactive Campus Map Layer Controller
 */

let heroPreviewMap = null;
let overviewMap = null;
let overviewMode = 'traffic';

function _drawOverviewLayers(engine, roads, nodes, mode, onRoadClick) {
  if (!engine) return;
  engine.clearLayer('roads');
  engine.clearLayer('nodes');

  roads.forEach((r) => {
    const st = r.current_state || {};
    const dis = r.active_disruption;
    const isBlocked = dis && ['Blocked', 'Under Maintenance', 'Temporarily Closed'].includes(dis.disruption_type);
    const score = mode === 'risk' ? (st.risk_score || 20) : (st.congestion_score || 25);
    const color = isBlocked ? '#E55353' : mode === 'routes' ? '#94A3B8' : colorForScore(score);

    engine.addPolyline('roads', r.coordinates, {
      color,
      weight: isBlocked ? 7 : mode === 'routes' ? 4 : 6,
      dashed: isBlocked,
      opacity: mode === 'routes' ? 0.55 : 0.90,
      tooltip:
        `<strong>${escapeHtml(r.road_name)}</strong><br/>` +
        `Traffic: ${escapeHtml(st.traffic_level)} (${st.congestion_score})<br/>` +
        `Risk: ${escapeHtml(st.risk_level)} (${st.risk_score})` +
        (dis ? `<br/><span style="color:#E55353;">${escapeHtml(dis.disruption_type)}</span>` : ''),
      onClick: onRoadClick ? () => onRoadClick(r) : null,
    });
  });

  nodes.forEach((n) => {
    engine.addCircleMarker('nodes', [n.lat, n.lng], {
      radius: 5.5,
      fillColor: '#123C32',
      strokeColor: '#B7F7D4',
      strokeWeight: 2,
      fillOpacity: 1,
      popupHtml: `<strong>${escapeHtml(n.name)}</strong> (${n.node_id})`,
    });
  });
}

function renderDashboardPreviewMap(roads, topology) {
  const center = (topology && topology.center) || [28.5455, 77.1925];

  if (document.getElementById('dashPreviewMap')) {
    if (!heroPreviewMap) {
      heroPreviewMap = new CampusMapEngine('dashPreviewMap', {
        center,
        zoom: 15,
        mode: 'roadmap',
        interactive: false,
      });
    } else if (window.GreenRoute.lastCenterKey !== center.join(',')) {
      heroPreviewMap.setView(center, 15);
    }
    heroPreviewMap.clearLayer('roads');
    roads.forEach((r) => {
      const score = r.current_state ? r.current_state.congestion_score : 25;
      heroPreviewMap.addPolyline('roads', r.coordinates, {
        color: colorForScore(score),
        weight: 4.5,
        opacity: 0.92,
      });
    });
    setTimeout(() => heroPreviewMap.invalidateSize(), 120);
  }

  if (document.getElementById('overviewCampusMap')) {
    if (!overviewMap) {
      const bm = document.getElementById('ovBasemapSelect')?.value || 'traffic';
      overviewMap = new CampusMapEngine('overviewCampusMap', { center, zoom: 16, mode: bm });
    } else if (window.GreenRoute.lastCenterKey !== center.join(',')) {
      overviewMap.setView(center, 16);
    }
    window.GreenRoute.lastCenterKey = center.join(',');
    const nodes = (topology && topology.nodes) || [];
    _drawOverviewLayers(overviewMap, roads, nodes, overviewMode, updateOverviewOverlay);
    if (roads.length) updateOverviewOverlay(roads[4] || roads[0]);
    if (typeof snapRoadsWithGoogleDirections === 'function') {
      snapRoadsWithGoogleDirections(roads, topology);
    }
    setTimeout(() => overviewMap.invalidateSize(), 150);
  }
}

function updateOverviewOverlay(r) {
  const st = r.current_state || {};
  document.getElementById('ovSelRoadName').textContent = `${r.road_name} (${r.road_id})`;
  const badge = document.getElementById('ovSelTrafficBadge');
  badge.className = `badge ${badgeClassForLevel(st.traffic_level)}`;
  badge.textContent = st.traffic_level;
  document.getElementById('ovSelCongScore').textContent = `${st.congestion_score} / 100`;
  document.getElementById('ovSelRiskStatus').textContent = st.risk_level;
  document.getElementById('ovSelMetricsLine').textContent =
    `${st.pedestrian_count} peds • ${st.vehicle_count} veh • ${r.has_stairs ? 'Stairs' : 'Step-Free'}`;
}

async function refreshOverviewMapMode() {
  const hour = document.getElementById('ovMapHour').value;
  const qs = hour !== '' ? `?hour=${encodeURIComponent(hour)}` : '';
  try {
    const data = await apiRequest(`/api/roads${qs}`);
    window.GreenRoute.roads = data.roads;
    window.GreenRoute.topology = data.topology;
    const nodes = (data.topology && data.topology.nodes) || [];
    _drawOverviewLayers(overviewMap, data.roads, nodes, overviewMode, updateOverviewOverlay);

    if (overviewMap) overviewMap.clearLayer('routes');
    if (overviewMode === 'routes' && overviewMap) {
      const rtRes = await apiRequest('/api/routes/optimize', {
        method: 'POST',
        body: JSON.stringify({ start_node: 'N1', end_node: 'N7', preference: 'safer', hour: hour !== '' ? Number(hour) : null }),
      });
      const rec = rtRes.routes.find((x) => x.route_key === 'safer') || rtRes.routes[0];
      if (rec) {
        overviewMap.addPolyline('routes', rec.coordinates, {
          color: '#123C32',
          weight: 7,
          opacity: 0.95,
          zIndex: 30,
          tooltip: `Safer Route: ${rec.distance_m} m (~${rec.walking_time_min}m walk)`,
        });
      }
    }
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function initMapControls() {
  document.querySelectorAll('#ovMapModeBtns .btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#ovMapModeBtns .btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      overviewMode = btn.dataset.mode;
      refreshOverviewMapMode();
    });
  });
  document.getElementById('ovMapHour').addEventListener('change', refreshOverviewMapMode);
  const ovBm = document.getElementById('ovBasemapSelect');
  if (ovBm) {
    ovBm.addEventListener('change', () => {
      if (overviewMap) overviewMap.setMode(ovBm.value);
    });
  }
}
