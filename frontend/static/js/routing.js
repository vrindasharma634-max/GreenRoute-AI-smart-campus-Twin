/**
 * GreenRoute AI - Accessibility & Disruption-Aware Student Navigation (Native Google Maps + OSM)
 */

let routingMap = null;

function initRoutingMap() {
  const el = document.getElementById('routingMap');
  if (!el) return;
  const center = (window.GreenRoute.topology && window.GreenRoute.topology.center) || [28.5455, 77.1925];

  if (!routingMap) {
    const bm = document.getElementById('rtBasemapSelect')?.value || 'traffic';
    routingMap = new CampusMapEngine('routingMap', { center, zoom: 16, mode: bm });
  } else {
    routingMap.setView(center, routingMap.zoom || 16);
  }

  routingMap.clearLayer('roads');
  (window.GreenRoute.roads || []).forEach((r) => {
    const dis = r.active_disruption;
    const isBlocked = dis && ['Blocked', 'Under Maintenance', 'Temporarily Closed'].includes(dis.disruption_type);
    routingMap.addPolyline('roads', r.coordinates, {
      color: isBlocked ? '#E55353' : '#94A3B8',
      weight: isBlocked ? 5 : 3.5,
      dashed: isBlocked,
      opacity: isBlocked ? 0.9 : 0.6,
      tooltip: isBlocked ? `BLOCKED: ${r.road_name}` : r.road_name,
    });
  });

  setTimeout(() => routingMap.invalidateSize(), 150);
}

async function runRouteOptimization() {
  const btn = document.getElementById('rtSubmitBtn');
  const wrap = document.getElementById('routeComparisonWrap');
  btn.disabled = true;
  btn.textContent = 'Computing...';

  const payload = {
    start_node: document.getElementById('rtStart').value,
    end_node: document.getElementById('rtEnd').value,
    preference: document.getElementById('rtPref').value,
    accessible_only: document.getElementById('rtAccessibleOnly').checked,
    algorithm: document.getElementById('rtAlgo').value,
    hour: Number(document.getElementById('rtHour').value || 9),
    weather: document.getElementById('rtWeather').value,
  };

  try {
    const res = await apiRequest('/api/routes/optimize', {
      method: 'POST',
      body: JSON.stringify(payload),
    });

    initRoutingMap();
    routingMap.clearLayer('paths');

    const styles = {
      shortest: { color: '#2563EB', weight: 5, dashed: true },
      safer: { color: '#17A673', weight: 6, dashed: false },
      recommended: { color: '#123C32', weight: 7, dashed: false },
    };

    const bounds = [];
    res.routes.forEach((rt) => {
      const st = styles[rt.route_key] || styles.recommended;
      routingMap.addPolyline('paths', rt.coordinates, {
        color: st.color,
        weight: st.weight,
        opacity: 0.94,
        dashed: st.dashed,
        zIndex: rt.route_key === res.recommended_key ? 35 : 25,
        tooltip: `${rt.route_name}: ${rt.distance_m} m | Walk ~${rt.walking_time_min}m | ${rt.accessibility_badge}`,
      });
      rt.coordinates.forEach((pt) => bounds.push(pt));
    });

    routingMap.addCircleMarker('paths', [res.start_node.lat, res.start_node.lng], {
      radius: 8,
      fillColor: '#17A673',
      strokeColor: '#FFFFFF',
      strokeWeight: 2.5,
      fillOpacity: 1,
      zIndex: 40,
      popupHtml: `Start: ${escapeHtml(res.start_node.name)}`,
    });

    routingMap.addCircleMarker('paths', [res.end_node.lat, res.end_node.lng], {
      radius: 8,
      fillColor: '#E55353',
      strokeColor: '#FFFFFF',
      strokeWeight: 2.5,
      fillOpacity: 1,
      zIndex: 40,
      popupHtml: `Destination: ${escapeHtml(res.end_node.name)}`,
    });

    if (bounds.length) routingMap.fitBounds(bounds);

    const rec = res.routes.find((r) => r.route_key === res.recommended_key) || res.routes[0];
    const blockedNote = res.blocked_road_ids && res.blocked_road_ids.length
      ? ` • Avoided Blocked: ${res.blocked_road_ids.join(', ')}`
      : '';

    wrap.innerHTML = `
      <div class="xai-compact-banner" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <div>
          <strong>${escapeHtml(rec.route_name)}</strong> (${escapeHtml(res.algorithm)}${escapeHtml(blockedNote)})
        </div>
        <div style="display:flex;gap:12px;" class="tabular">
          <span><strong>${rec.distance_m} m</strong></span>
          <span>Walk ~<strong>${rec.walking_time_min} min</strong> (sim)</span>
          <span class="badge ${rec.has_stairs ? 'badge-medium' : 'badge-low'}">${escapeHtml(rec.accessibility_badge)}</span>
        </div>
      </div>

      <div class="route-cards-grid">
        ${res.routes
          .map((rt) => {
            const isPrimary = rt.route_key === res.recommended_key;
            const accent = rt.route_key === 'safer' ? '#17A673' : rt.route_key === 'shortest' ? '#2563EB' : '#123C32';
            return `
              <div class="route-card ${isPrimary ? 'highlighted' : ''}">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <strong style="color:${accent};font-size:13.5px;">${escapeHtml(rt.route_name)}</strong>
                  <span class="badge ${isPrimary ? 'badge-low' : 'badge-neutral'}">${escapeHtml(rt.recommendation)}</span>
                </div>
                <div class="route-stat-row"><span>Distance</span><strong class="tabular">${rt.distance_m} m</strong></div>
                <div class="route-stat-row"><span>Walk Time (Sim)</span><strong class="tabular">${rt.walking_time_min} min</strong></div>
                <div class="route-stat-row"><span>Crowd Level</span><span class="badge ${badgeClassForLevel(rt.crowd_level)}">${escapeHtml(rt.crowd_level)}</span></div>
                <div class="route-stat-row"><span>Accessibility</span><span class="badge ${rt.has_stairs ? 'badge-medium' : 'badge-low'}">${escapeHtml(rt.accessibility_badge)}</span></div>
                <div class="route-stat-row"><span>Safety Risk</span><strong class="tabular">${rt.risk_score} / 100</strong></div>
                <div class="muted-xs" style="border-top:1px solid var(--border);padding-top:6px;">
                  ${rt.segments.map((s) => escapeHtml(s.road_name)).join(' → ')}
                </div>
                ${rt.obstacles && rt.obstacles.length ? `<div class="muted-xs" style="color:#B45309;">Note: ${escapeHtml(rt.obstacles[0])}</div>` : ''}
              </div>
            `;
          })
          .join('')}
      </div>
    `;
    showToast('Campus routes updated.', 'success');
  } catch (err) {
    wrap.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
    showToast(err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Find Campus Routes';
  }
}

function initRoutingModule() {
  document.querySelectorAll('#rtPrefButtons .btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#rtPrefButtons .btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('rtPref').value = btn.dataset.pref;
      if (btn.dataset.pref === 'accessible') {
        document.getElementById('rtAccessibleOnly').checked = true;
      }
    });
  });

  const rtBm = document.getElementById('rtBasemapSelect');
  if (rtBm) {
    rtBm.addEventListener('change', () => {
      if (routingMap) routingMap.setMode(rtBm.value);
    });
  }

  document.getElementById('routeOptimizeForm').addEventListener('submit', (e) => {
    e.preventDefault();
    runRouteOptimization();
  });
}
