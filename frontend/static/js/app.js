/**
 * GreenRoute AI - Smart Campus Digital Twin Router, Overview & Global Controls
 */

const VIEW_META = {
  dashboard: ['Campus Overview', 'Campus Mobility Intelligence'],
  'digital-twin': ['Mobility Digital Twin', 'Interactive Campus Network & Flow Simulator'],
  navigation: ['Student Navigation', 'Accessibility & Disruption-Aware Routing'],
  predictions: ['Predictive Mobility', 'Schedule-Aware Multi-Horizon ML Studio'],
  explain: ['Explainable AI', 'SHAP Feature Attribution Workspace'],
  simulator: ['Campus Scenario Lab', 'Campus Crisis & Policy Simulator'],
  safety: ['Pedestrian Safety', 'Pedestrian Conflict Intelligence'],
  events: ['Campus Events', 'Event-Aware Mobility Impact'],
  disruptions: ['Disruption Manager', 'Pathway Closures & Before/After Rerouting'],
  shuttles: ['Shuttle Intelligence', 'Simulated Campus Shuttle Operations'],
  reports: ['Community Reports', 'Campus Mobility Crowdsourced Reporting'],
  analytics: ['Analytics & Reports', 'Mobility Trends, Parking, Anomalies & Model Metrics'],
  settings: ['Settings', 'Platform Configuration'],
};

function navigateTo(viewKey) {
  document.querySelectorAll('#sidebarNav .nav-item').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === viewKey);
  });
  document.querySelectorAll('.view-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `view-${viewKey}`);
  });

  const meta = VIEW_META[viewKey] || VIEW_META.dashboard;
  document.getElementById('breadcrumbCurrent').textContent = meta[0];
  document.getElementById('pageTitle').textContent = meta[1];
  document.getElementById('sidebar').classList.remove('open');

  if (viewKey === 'dashboard') loadDashboard();
  if (viewKey === 'digital-twin') loadDigitalTwin();
  if (viewKey === 'navigation') initRoutingMap();
  if (viewKey === 'safety') loadPedestrianSafety();
  if (viewKey === 'events') loadCampusEvents();
  if (viewKey === 'disruptions') loadDisruptions();
  if (viewKey === 'shuttles') loadShuttles();
  if (viewKey === 'reports') loadCommunityReports();
  if (viewKey === 'analytics') {
    loadAnalytics();
    loadModelMetrics();
  }
  if (viewKey === 'settings') loadSettings();
  if (viewKey === 'explain' && !document.getElementById('xaiDriverCards').children.length) {
    runDedicatedXaiExplanation();
  }
}

function populateDropdowns(roads, nodes) {
  ['psRoad', 'xaiRoad', 'labRoad', 'disRoad', 'anRoad'].forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    sel.innerHTML = roads
      .map((r) => `<option value="${r.road_id}">${escapeHtml(r.road_name)} (${r.road_id})</option>`)
      .join('');
  });

  ['anFilterRoad', 'anlRoad'].forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    const first = sel.options[0] ? sel.options[0].outerHTML : '<option value="">All Roads</option>';
    sel.innerHTML = first + roads.map((r) => `<option value="${r.road_id}">${escapeHtml(r.road_name)}</option>`).join('');
  });

  ['rtStart', 'rtEnd'].forEach((id, idx) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    sel.innerHTML = nodes.map((n) => `<option value="${n.node_id}">${escapeHtml(n.name)}</option>`).join('');
    if (idx === 1 && nodes.length > 6) sel.selectedIndex = 6;
  });

  const repLoc = document.getElementById('repLocation');
  if (repLoc && !repLoc.options.length) {
    repLoc.innerHTML =
      roads.map((r) => `<option value="${r.road_id}">${escapeHtml(r.road_name)} (Path/Road)</option>`).join('') +
      nodes.map((n) => `<option value="${n.node_id}">${escapeHtml(n.name)} (Building/Gate)</option>`).join('');
  }
}

let overviewLiveTimer = null;

async function loadDashboard(silentTick = false) {
  const dateFilter = document.getElementById('globalDateFilter').value;
  const qs = dateFilter ? `?date=${encodeURIComponent(dateFilter)}` : '';

  try {
    const data = await apiRequest(`/api/dashboard${qs}`);
    window.GreenRoute.roads = data.roads;
    window.GreenRoute.topology = data.topology;
    window.GreenRoute.nodes = data.topology.nodes;

    const badgeEl = document.getElementById('activeCampusBadge');
    if (badgeEl && data.topology.campus_name) {
      badgeEl.textContent = data.topology.campus_name;
    }
    const resetBtn = document.getElementById('resetCampusBtn');
    if (resetBtn) {
      resetBtn.classList.toggle('hidden', !data.topology.is_relocated);
    }

    if (!document.getElementById('psRoad').options.length) {
      populateDropdowns(data.roads, data.topology.nodes);
    }

    const dateSel = document.getElementById('globalDateFilter');
    if (dateSel.options.length <= 1 && data.available_dates) {
      data.available_dates.forEach((dt) => {
        const opt = document.createElement('option');
        opt.value = dt;
        opt.textContent = dt;
        dateSel.appendChild(opt);
      });
    }

    const k = data.kpis;
    document.getElementById('aiEngineText').textContent = dateFilter
      ? `Replay (${dateFilter})`
      : k.ai_engine_active
      ? 'LIVE • AI Engine Active'
      : 'Standby';
    document.getElementById('heroModelStatus').textContent = k.ai_engine_active
      ? `7 Campus Models Live • ${k.model_accuracy_pct}% Acc`
      : 'Models Standby';
    document.getElementById('heroPeakChip').textContent = `Peak: ${k.predicted_peak_time}`;

    if (silentTick) {
      document.getElementById('kpiCongVal').textContent = Number(k.avg_congestion_score).toFixed(1);
      document.getElementById('kpiFlowVal').textContent = `${Math.round(k.avg_traffic_volume)} v/h`;
      document.getElementById('kpiParkVal').textContent = `${Number(k.parking_availability_pct).toFixed(1)}%`;
      document.getElementById('kpiModelAcc').textContent = `${Number(k.model_accuracy_pct).toFixed(1)}%`;
    } else {
      animateNumber('kpiCongVal', k.avg_congestion_score, '', 1);
      animateNumber('kpiFlowVal', k.avg_traffic_volume, ' v/h', 0);
      animateNumber('kpiParkVal', k.parking_availability_pct, '%', 1);
      animateNumber('kpiModelAcc', k.model_accuracy_pct, '%', 1);
    }
    document.getElementById('kpiCongStatus').textContent = k.congestion_status;
    document.getElementById('kpiPeakLabel').textContent = k.predicted_peak_time.split(' ')[0];
    document.getElementById('kpiRiskVal').textContent = `${k.high_risk_roads_count}/${k.total_roads}`;
    document.getElementById('kpiRiskShare').textContent = `${Math.round((k.high_risk_roads_count / Math.max(1, k.total_roads)) * 100)}%`;

    document.getElementById('kpiParkSpaces').textContent = `${k.parking_available_spaces} free`;
    document.getElementById('kpiParkBar').style.width = `${k.parking_availability_pct}%`;

    document.getElementById('kpiDisruptVal').textContent = k.active_disruptions_count ?? 0;
    document.getElementById('kpiEventsChip').textContent = `${k.upcoming_events_count ?? 0} events`;
    document.getElementById('kpiModelR2').textContent = `R² ${k.congestion_r2}`;

    const sp = data.sparklines || {};
    renderSparklineSVG('sparkFlow', sp.traffic_flow, '#17A673');
    renderSparklineSVG('sparkCong', sp.congestion, '#F5A623');
    renderSparklineSVG('sparkRisk', sp.risk, '#E55353');

    // Notifications popover
    const alerts = data.recent_alerts || [];
    const dis = data.active_disruptions || [];
    document.getElementById('notifBadge').textContent = alerts.length + dis.length;
    document.getElementById('notifList').innerHTML =
      dis.slice(0, 2).map((d) => `
        <div class="feed-item">
          <div><strong style="font-size:12px;">${escapeHtml(d.road_name)}</strong><div class="muted-xs">${escapeHtml(d.disruption_type)}</div></div>
          <span class="badge ${badgeClassForLevel(d.severity)}">${escapeHtml(d.severity)}</span>
        </div>
      `).join('') +
      alerts.slice(0, 2).map((a) => `
        <div class="feed-item">
          <div><strong style="font-size:12px;">${escapeHtml(a.road_name)}</strong><div class="muted-xs">${escapeHtml(a.anomaly_type)}</div></div>
          <span class="badge ${badgeClassForLevel(a.severity)}">${escapeHtml(a.severity)}</span>
        </div>
      `).join('');

    // Overview Feeds: Events, Disruptions, Community Reports
    const evList = data.upcoming_events || [];
    document.getElementById('ovEventsFeed').innerHTML = evList.length
      ? evList.slice(0, 3).map((ev) => `
        <div class="feed-item">
          <div><strong style="font-size:12.5px;">${escapeHtml(ev.event_name)}</strong><div class="muted-xs">${escapeHtml(ev.building_name)} • ${ev.start_time}</div></div>
          <span class="badge badge-info">${ev.expected_attendance}</span>
        </div>
      `).join('')
      : '<div class="empty-state">No upcoming events</div>';

    document.getElementById('ovDisruptFeed').innerHTML = dis.length
      ? dis.slice(0, 3).map((d) => `
        <div class="feed-item">
          <div><strong style="font-size:12.5px;">${escapeHtml(d.road_name)}</strong><div class="muted-xs">${escapeHtml(d.reason)}</div></div>
          <span class="badge ${badgeClassForLevel(d.severity)}">${escapeHtml(d.disruption_type)}</span>
        </div>
      `).join('')
      : '<div class="empty-state">All pathways clear</div>';

    const reps = data.recent_reports || [];
    document.getElementById('ovReportsFeed').innerHTML = reps.length
      ? reps.slice(0, 3).map((r) => `
        <div class="feed-item">
          <div><strong style="font-size:12.5px;">${escapeHtml(r.category)}</strong><div class="muted-xs">${escapeHtml(r.location_name)}</div></div>
          <span class="badge ${r.status === 'Verified' ? 'badge-low' : 'badge-medium'}">${escapeHtml(r.status)}</span>
        </div>
      `).join('')
      : '<div class="empty-state">No reports</div>';

    // Hourly Trend Chart
    renderChart('dashTrendChart', {
      type: 'line',
      data: {
        labels: data.hourly_trend.map((h) => `${String(h.hour).padStart(2, '0')}:00`),
        datasets: [
          { label: 'Congestion Score', data: data.hourly_trend.map((h) => h.avg_congestion), borderColor: '#123C32', backgroundColor: 'rgba(23,166,115,0.14)', fill: true, tension: 0.35, borderWidth: 2.5 },
          { label: 'Risk Score', data: data.hourly_trend.map((h) => h.avg_risk), borderColor: '#F5A623', tension: 0.35, borderWidth: 2 },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 100 } } },
    });

    const congLabels = ['Low', 'Medium', 'High', 'Severe'];
    renderChart('dashCongDistChart', {
      type: 'doughnut',
      data: {
        labels: congLabels,
        datasets: [{ data: congLabels.map((l) => data.congestion_distribution[l] || 0), backgroundColor: ['#17A673', '#F5A623', '#F97316', '#E55353'], borderWidth: 0 }],
      },
      options: { responsive: true, maintainAspectRatio: false, cutout: '66%' },
    });

    renderDashboardPreviewMap(data.roads, data.topology);
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function initGlobalControls() {
  document.getElementById('sidebarCollapseBtn').addEventListener('click', () => {
    document.getElementById('appLayout').classList.toggle('sidebar-collapsed');
    setTimeout(() => {
      Object.values(window.GreenRoute.mapEngines || {}).forEach((eng) => {
        if (eng && typeof eng.invalidateSize === 'function') eng.invalidateSize();
      });
    }, 240);
  });

  document.getElementById('globalDateFilter').addEventListener('change', loadDashboard);

  const notifBtn = document.getElementById('notifBtn');
  const notifPopover = document.getElementById('notifPopover');
  notifBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    notifPopover.classList.toggle('hidden');
  });

  const input = document.getElementById('globalRoadSearch');
  const dropdown = document.getElementById('roadSearchResults');

  const triggerCampusRelocate = () => {
    const query = input.value.trim();
    if (!query) return;
    dropdown.classList.add('hidden');
    relocateLiveCampus(query);
  };

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      triggerCampusRelocate();
    }
  });

  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    if (!q) {
      dropdown.classList.add('hidden');
      return;
    }
    const matches = (window.GreenRoute.roads || []).filter(
      (r) => r.road_name.toLowerCase().includes(q) || r.road_id.toLowerCase().includes(q)
    );
    dropdown.innerHTML =
      matches.slice(0, 4).map((r) => `
          <div class="search-result-item" data-road="${r.road_id}">
            <strong>${escapeHtml(r.road_name)}</strong>
            <div class="muted-xs">${escapeHtml(r.current_state.traffic_level)} • ${escapeHtml(r.current_state.risk_level)}</div>
          </div>
        `).join('') +
      `<div class="search-result-item" id="googlePlaceSearchBtn" style="background:rgba(23,166,115,0.08);">
         <strong>Relocate Live Twin to "${escapeHtml(input.value.trim())}"</strong>
         <div class="muted-xs">Move Digital Twin, Navigation &amp; Live Google Traffic here</div>
       </div>`;

    dropdown.querySelectorAll('.search-result-item[data-road]').forEach((item) => {
      item.addEventListener('click', () => {
        dropdown.classList.add('hidden');
        input.value = '';
        navigateTo('digital-twin');
      });
    });

    const gmBtn = document.getElementById('googlePlaceSearchBtn');
    if (gmBtn) gmBtn.addEventListener('click', triggerCampusRelocate);
    dropdown.classList.remove('hidden');
  });

  const resetBtn = document.getElementById('resetCampusBtn');
  if (resetBtn) {
    resetBtn.addEventListener('click', resetLiveCampus);
  }

  // Keep Campus Overview genuinely live every 10 seconds when in Live Now mode
  if (!overviewLiveTimer) {
    overviewLiveTimer = setInterval(() => {
      const isOverview = document.getElementById('view-dashboard')?.classList.contains('active');
      const isLiveMode = !document.getElementById('globalDateFilter')?.value;
      if (isOverview && isLiveMode) {
        loadDashboard(true);
      }
    }, 10000);
  }

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.search-box')) dropdown.classList.add('hidden');
    if (!e.target.closest('#notifBtn') && !e.target.closest('#notifPopover')) notifPopover.classList.add('hidden');
  });
}

async function loadSettings() {
  try {
    const res = await apiRequest('/api/settings');
    const s = res.settings;
    if (s.route_weights) {
      document.getElementById('setWDist').value = s.route_weights.distance;
      document.getElementById('setWCong').value = s.route_weights.congestion;
      document.getElementById('setWRisk').value = s.route_weights.risk;
      document.getElementById('setWPed').value = s.route_weights.pedestrian_conflict;
    }
    if (s.prediction_settings) {
      document.getElementById('setCongThresh').value = s.prediction_settings.congestion_alert_threshold;
      document.getElementById('setRiskThresh').value = s.prediction_settings.risk_alert_threshold;
    }
    if (s.dashboard_preferences) {
      document.getElementById('setDefHour').value = s.dashboard_preferences.default_hour;
      document.getElementById('setDefWeather').value = s.dashboard_preferences.default_weather;
    }
    const info = res.app_info;
    document.getElementById('settingsAppInfo').innerHTML = `
      <div class="feed-item"><strong>Platform</strong><span>${escapeHtml(info.app_name)} v${escapeHtml(info.version)}</span></div>
      <div class="feed-item"><strong>Digital Twin</strong><span>${escapeHtml(info.network_label)}</span></div>
      <div class="feed-item"><strong>Google Maps Live API</strong><span class="badge ${info.google_maps_live ? 'badge-low' : 'badge-neutral'}">${info.google_maps_live ? 'Connected (Live TrafficLayer)' : 'OpenStreetMap Only'}</span></div>
      <div class="feed-item"><strong>ML Stack</strong><span class="muted-xs">7 Models: XGBoost, Random Forest, Schedule Crowd RF, Isolation Forest, SHAP, Dijkstra/A*</span></div>
    `;
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function initSettingsModule() {
  document.getElementById('settingsForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      await apiRequest('/api/settings', {
        method: 'PUT',
        body: JSON.stringify({
          route_weights: {
            distance: Number(document.getElementById('setWDist').value),
            congestion: Number(document.getElementById('setWCong').value),
            risk: Number(document.getElementById('setWRisk').value),
            pedestrian_conflict: Number(document.getElementById('setWPed').value),
          },
          prediction_settings: {
            congestion_alert_threshold: Number(document.getElementById('setCongThresh').value),
            risk_alert_threshold: Number(document.getElementById('setRiskThresh').value),
            auto_log_predictions: true,
            enable_shap_explanations: true,
          },
          dashboard_preferences: {
            default_hour: Number(document.getElementById('setDefHour').value),
            default_weather: document.getElementById('setDefWeather').value,
            map_default_view: 'traffic',
            refresh_interval_sec: 60,
          },
        }),
      });
      showToast('Configuration saved.', 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
}

document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('#sidebarNav .nav-item').forEach((btn) => {
    btn.addEventListener('click', () => navigateTo(btn.dataset.view));
  });

  document.getElementById('mobileMenuBtn').addEventListener('click', () => {
    document.getElementById('sidebar').classList.toggle('open');
  });

  document.getElementById('logoutBtn').addEventListener('click', async () => {
    const ok = await showConfirm('Sign Out', 'End your GreenRoute AI session?');
    if (!ok) return;
    await apiRequest('/api/auth/logout', { method: 'POST' });
    window.location.href = '/login';
  });

  initGlobalControls();
  initMapControls();
  initDigitalTwinControls();
  initPredictionModules();
  initSimulatorModule();
  initRoutingModule();
  initCampusOpsModules();
  initAnomalyModule();
  initParkingModule();
  initAnalyticsSubtabs();
  initSettingsModule();

  loadDashboard();
});
