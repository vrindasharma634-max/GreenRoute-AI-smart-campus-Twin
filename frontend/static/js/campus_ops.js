/**
 * GreenRoute AI - Campus Events, Disruptions, Pedestrian Safety, Shuttles & Community Reports
 */

let safetyMap = null;
let shuttleMap = null;

/* ==================== 1. PEDESTRIAN SAFETY (CONFLICT INTELLIGENCE) ==================== */
async function loadPedestrianSafety() {
  const hour = document.getElementById('safetyHourFilter').value;
  const qs = hour ? `?hour=${encodeURIComponent(hour)}` : '';
  try {
    const res = await apiRequest(`/api/campus/safety/conflicts${qs}`);
    const zones = res.conflict_zones || [];

    const center = (window.GreenRoute.topology && window.GreenRoute.topology.center) || [28.5455, 77.1925];
    if (!safetyMap) {
      safetyMap = new CampusMapEngine('safetyConflictMap', { center, zoom: 16, mode: 'traffic' });
    } else {
      safetyMap.setView(center, safetyMap.zoom || 16);
    }
    safetyMap.clearLayer('zones');
    zones.forEach((z) => {
      safetyMap.addPolyline('zones', z.coordinates, {
        color: colorForScore(z.risk_score),
        weight: 6,
        opacity: 0.9,
        tooltip: `<strong>${escapeHtml(z.road_name)}</strong> (${escapeHtml(z.conflict_zone_type)})<br/>Risk: ${z.risk_score} (${z.risk_level})`,
      });
    });
    setTimeout(() => safetyMap.invalidateSize(), 150);

    const top = zones.slice(0, 8);
    renderChart('safetyHotspotChart', {
      type: 'bar',
      data: {
        labels: top.map((z) => `${z.road_name} (${z.conflict_zone_type})`),
        datasets: [
          {
            label: 'ML Risk Score',
            data: top.map((z) => z.risk_score),
            backgroundColor: top.map((z) => colorForScore(z.risk_score)),
            borderRadius: 5,
          },
          {
            label: 'Conflict Index',
            data: top.map((z) => z.conflict_index),
            backgroundColor: 'rgba(18, 60, 50, 0.35)',
            borderRadius: 5,
          },
        ],
      },
      options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, scales: { x: { min: 0, max: 100 } } },
    });

    document.getElementById('safetyZoneCards').innerHTML = zones.slice(0, 6).map((z) => `
      <div class="route-card">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>${escapeHtml(z.road_name)}</strong>
          <span class="badge ${badgeClassForLevel(z.risk_level)}">${escapeHtml(z.risk_level)}</span>
        </div>
        <div class="muted-xs">Hotspot: <strong>${escapeHtml(z.conflict_zone_type)}</strong></div>
        <div class="route-stat-row"><span>Vehicles / Peds</span><strong>${z.vehicle_count} / ${z.pedestrian_count}</strong></div>
        <div class="route-stat-row"><span>Risk Score</span><strong>${z.risk_score} / 100</strong></div>
        <div class="muted-xs" style="border-top:1px solid var(--border);padding-top:6px;">${escapeHtml(z.recommended_action)}</div>
      </div>
    `).join('');
  } catch (err) {
    showToast(err.message, 'error');
  }
}

/* ==================== 2. CAMPUS EVENTS ==================== */
async function loadCampusEvents() {
  try {
    const res = await apiRequest('/api/campus/events');
    const events = res.events || [];
    const buildings = res.buildings || [];

    const bSel = document.getElementById('evBuilding');
    if (bSel && !bSel.options.length) {
      bSel.innerHTML = buildings.map((b) => `<option value="${b.building_id}">${escapeHtml(b.name)}</option>`).join('');
    }

    const wrap = document.getElementById('eventsListWrap');
    wrap.innerHTML = events.length
      ? events.map((ev) => `
        <div class="feed-item" style="align-items:flex-start;">
          <div>
            <strong>${escapeHtml(ev.event_name)}</strong> <span class="badge badge-info">${escapeHtml(ev.event_type)}</span>
            <div class="muted-xs">${escapeHtml(ev.building_name)} • ${ev.start_time}–${ev.end_time} • ${ev.expected_attendance} attendees</div>
            <div class="muted-xs" style="margin-top:3px;">
              Gate Surge: <strong>${ev.mobility_impact.gate_surge_pct}%</strong> • Parking Pressure: <strong>${ev.mobility_impact.parking_pressure_pct}%</strong>
            </div>
          </div>
          <button class="btn btn-ghost btn-sm" onclick="deleteCampusEvent(${ev.id})">Remove</button>
        </div>
      `).join('')
      : '<div class="empty-state">No scheduled events.</div>';

    // Impact chart for top active event
    const primary = events[0];
    if (primary && primary.mobility_impact && primary.mobility_impact.nearby_paths.length) {
      const paths = primary.mobility_impact.nearby_paths;
      renderChart('eventsImpactChart', {
        type: 'bar',
        data: {
          labels: paths.map((p) => p.road_name),
          datasets: [
            { label: 'Baseline Demand', data: paths.map((p) => p.baseline_demand), backgroundColor: '#94A3B8', borderRadius: 4 },
            { label: `With ${primary.event_name}`, data: paths.map((p) => p.event_demand), backgroundColor: '#17A673', borderRadius: 4 },
          ],
        },
        options: { responsive: true, maintainAspectRatio: false },
      });
    }
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function deleteCampusEvent(id) {
  await apiRequest(`/api/campus/events/${id}`, { method: 'DELETE' });
  showToast('Event removed.', 'info');
  loadCampusEvents();
}

/* ==================== 3. DISRUPTION MANAGER ==================== */
async function loadDisruptions() {
  try {
    const res = await apiRequest('/api/campus/disruptions');
    const items = res.disruptions || [];
    document.getElementById('disruptionsListWrap').innerHTML = items.length
      ? items.map((d) => `
        <div class="feed-item">
          <div>
            <strong>${escapeHtml(d.road_name)}</strong>
            <span class="badge ${badgeClassForLevel(d.severity)}">${escapeHtml(d.disruption_type)}</span>
            <div class="muted-xs">${escapeHtml(d.reason)} • Expires: ${escapeHtml(d.expires_at)}</div>
          </div>
          <button class="btn ${d.is_active ? 'btn-secondary' : 'btn-emerald'} btn-sm" onclick="toggleDisruptionState(${d.id})">
            ${d.is_active ? 'Clear' : 'Reactivate'}
          </button>
        </div>
      `).join('')
      : '<div class="empty-state">No disruptions recorded.</div>';

    loadDisruptionImpact();
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function toggleDisruptionState(id) {
  await apiRequest(`/api/campus/disruptions/${id}/toggle`, { method: 'PATCH' });
  showToast('Disruption status updated.', 'success');
  loadDisruptions();
}

async function loadDisruptionImpact() {
  const box = document.getElementById('disruptionImpactBox');
  try {
    const res = await apiRequest('/api/campus/disruptions/impact', {
      method: 'POST',
      body: JSON.stringify({ start_node: 'N1', end_node: 'N7' }),
    });
    const b = res.before;
    const a = res.after;
    const d = res.deltas;
    box.innerHTML = `
      <div class="grid-2" style="margin-bottom:0;">
        <div class="kpi-card" style="background:var(--bg-canvas);">
          <div class="kpi-label">Before Disruptions (Baseline)</div>
          <div class="kpi-value">${b.distance_m} m</div>
          <div class="muted-xs">~${b.walking_time_min} min walk • Cost ${b.route_cost}</div>
          <div class="muted-xs">${b.segments.map((s) => escapeHtml(s.road_name)).join(' → ')}</div>
        </div>
        <div class="kpi-card" style="background:var(--bg-canvas);border-color:${d.rerouted ? '#F5A623' : '#17A673'};">
          <div class="kpi-label">After Active Disruptions ${d.rerouted ? '<span class="badge badge-medium">Rerouted</span>' : '<span class="badge badge-low">Unchanged</span>'}</div>
          <div class="kpi-value">${a.distance_m} m <span class="muted-xs">(${d.distance_delta_m >= 0 ? '+' : ''}${d.distance_delta_m} m)</span></div>
          <div class="muted-xs">~${a.walking_time_min} min walk (${d.walk_time_delta_min >= 0 ? '+' : ''}${d.walk_time_delta_min} m) • Cost ${a.route_cost}</div>
          <div class="muted-xs">${a.segments.map((s) => escapeHtml(s.road_name)).join(' → ')}</div>
        </div>
      </div>
    `;
  } catch (err) {
    box.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
  }
}

/* ==================== 4. SHUTTLE INTELLIGENCE ==================== */
async function loadShuttles() {
  try {
    const res = await apiRequest('/api/campus/shuttles');
    const shuttles = res.shuttles || [];

    const stopSel = document.getElementById('shStop');
    if (stopSel && !stopSel.options.length && window.GreenRoute.nodes.length) {
      stopSel.innerHTML = window.GreenRoute.nodes
        .map((n) => `<option value="${n.node_id} - ${escapeHtml(n.name)}">${n.node_id} - ${escapeHtml(n.name)}</option>`)
        .join('');
    }

    document.getElementById('shuttleCardsWrap').innerHTML = shuttles.map((s) => `
      <div class="feed-item" style="border-left:4px solid ${s.color};">
        <div>
          <strong>${escapeHtml(s.route_name)}</strong>
          <div class="muted-xs">At: ${escapeHtml(s.current_stop)} • Next: ~${s.next_arrival_min} min</div>
        </div>
        <div style="text-align:right;">
          <span class="badge ${s.delay_min > 3 ? 'badge-high' : 'badge-low'}">${escapeHtml(s.status)}</span>
          <div class="muted-xs">${escapeHtml(s.crowd_level)}</div>
        </div>
      </div>
    `).join('');

    const center = (window.GreenRoute.topology && window.GreenRoute.topology.center) || [28.5455, 77.1925];
    if (!shuttleMap) {
      shuttleMap = new CampusMapEngine('shuttleMap', { center, zoom: 16, mode: 'traffic' });
    } else {
      shuttleMap.setView(center, shuttleMap.zoom || 16);
    }
    shuttleMap.clearLayer('shuttles');
    shuttles.forEach((s) => {
      shuttleMap.addPolyline('shuttles', s.stop_coords, {
        color: s.color,
        weight: 5,
        opacity: 0.85,
        tooltip: `${s.route_name}: ${s.status}`,
      });
      s.stop_details.forEach((st, idx) => {
        shuttleMap.addCircleMarker('shuttles', s.stop_coords[idx], {
          radius: 6,
          fillColor: s.color,
          strokeColor: '#FFFFFF',
          strokeWeight: 2,
          fillOpacity: 1,
          popupHtml: `<strong>${escapeHtml(st.name)}</strong><br/>${escapeHtml(s.route_name)} • ${escapeHtml(s.status)}`,
        });
      });
    });
    setTimeout(() => shuttleMap.invalidateSize(), 150);
  } catch (err) {
    showToast(err.message, 'error');
  }
}

/* ==================== 5. COMMUNITY REPORTS ==================== */
async function loadCommunityReports() {
  const status = document.getElementById('repFilterStatus').value;
  const qs = status ? `?status=${encodeURIComponent(status)}` : '';
  try {
    const res = await apiRequest(`/api/campus/reports${qs}`);
    const reports = res.reports || [];
    document.getElementById('communityReportsList').innerHTML = reports.length
      ? reports.map((r) => `
        <div class="feed-item" style="align-items:flex-start;">
          <div>
            <strong>${escapeHtml(r.category)}</strong> — ${escapeHtml(r.location_name)}
            <span class="badge ${r.status === 'Verified' ? 'badge-low' : r.status === 'Resolved' ? 'badge-info' : 'badge-medium'}">${escapeHtml(r.status)}</span>
            <div class="muted-xs" style="margin-top:3px;">${escapeHtml(r.description)}</div>
            <div class="muted-xs">${escapeHtml(r.reported_at)} ${r.photo_name ? '• 📷 ' + escapeHtml(r.photo_name) : ''}</div>
          </div>
          <div style="display:flex;gap:5px;flex-shrink:0;">
            ${r.status === 'Pending' ? `<button class="btn btn-emerald btn-sm" onclick="moderateReport(${r.id}, 'Verified')">Verify</button>` : ''}
            ${r.status !== 'Resolved' ? `<button class="btn btn-secondary btn-sm" onclick="moderateReport(${r.id}, 'Resolved')">Resolve</button>` : ''}
          </div>
        </div>
      `).join('')
      : '<div class="empty-state">No community reports found.</div>';
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function moderateReport(id, status) {
  await apiRequest(`/api/campus/reports/${id}/moderate`, {
    method: 'PATCH',
    body: JSON.stringify({ status }),
  });
  showToast(`Report marked as ${status}.`, 'success');
  loadCommunityReports();
}

function initCampusOpsModules() {
  document.getElementById('safetyHourFilter').addEventListener('change', loadPedestrianSafety);

  document.getElementById('campusEventForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      await apiRequest('/api/campus/events', {
        method: 'POST',
        body: JSON.stringify({
          event_name: document.getElementById('evName').value,
          event_type: document.getElementById('evType').value,
          building_id: document.getElementById('evBuilding').value,
          start_time: document.getElementById('evStart').value,
          end_time: document.getElementById('evEnd').value,
          expected_attendance: Number(document.getElementById('evAtt').value),
        }),
      });
      document.getElementById('evName').value = '';
      showToast('Campus event added & mobility impact calculated.', 'success');
      loadCampusEvents();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  document.getElementById('disruptionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      await apiRequest('/api/campus/disruptions', {
        method: 'POST',
        body: JSON.stringify({
          road_id: document.getElementById('disRoad').value,
          disruption_type: document.getElementById('disType').value,
          severity: document.getElementById('disSeverity').value,
          reason: document.getElementById('disReason').value,
          duration_hours: Number(document.getElementById('disHours').value),
        }),
      });
      document.getElementById('disReason').value = '';
      showToast('Disruption applied to campus digital twin.', 'success');
      loadDisruptions();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  document.getElementById('shDelay').addEventListener('input', () => {
    document.getElementById('shDelayVal').textContent = `${document.getElementById('shDelay').value} min`;
  });
  document.getElementById('shuttleSimForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    await apiRequest('/api/campus/shuttles/simulate', {
      method: 'POST',
      body: JSON.stringify({
        route_id: document.getElementById('shRouteSelect').value,
        delay_min: Number(document.getElementById('shDelay').value),
        crowd_level: document.getElementById('shCrowd').value,
        current_stop: document.getElementById('shStop').value,
      }),
    });
    showToast('Shuttle telemetry updated.', 'success');
    loadShuttles();
  });

  document.getElementById('communityReportForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const photoInput = document.getElementById('repPhoto');
    const photoName = photoInput.files && photoInput.files[0] ? photoInput.files[0].name : null;
    try {
      await apiRequest('/api/campus/reports', {
        method: 'POST',
        body: JSON.stringify({
          category: document.getElementById('repCategory').value,
          location_id: document.getElementById('repLocation').value,
          description: document.getElementById('repDesc').value,
          photo_name: photoName,
        }),
      });
      document.getElementById('repDesc').value = '';
      photoInput.value = '';
      showToast('Report submitted for moderation.', 'success');
      loadCommunityReports();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
}
