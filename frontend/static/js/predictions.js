/**
 * GreenRoute AI - Schedule-Aware Predictive Mobility & Visual SHAP Explainability
 */

function syncStudioSliders() {
  document.getElementById('psMovVal').textContent = document.getElementById('psMoving').value;
  document.getElementById('psStartClsVal').textContent = document.getElementById('psStartCls').value;
  document.getElementById('psEndClsVal').textContent = document.getElementById('psEndCls').value;
  document.getElementById('psEvAttVal').textContent = document.getElementById('psEvAtt').value;
  document.getElementById('psOccVal').textContent = `${document.getElementById('psOccupancy').value}%`;
  document.getElementById('psVehVal').textContent = document.getElementById('psVehicles').value;
  document.getElementById('psSpdVal').textContent = `${document.getElementById('psSpeed').value} km/h`;
}

function applyStudioPreset(preset) {
  if (preset === 'rush') {
    document.getElementById('psMoving').value = 1850;
    document.getElementById('psStartCls').value = 22;
    document.getElementById('psEndCls').value = 18;
    document.getElementById('psEvAtt').value = 200;
    document.getElementById('psOccupancy').value = 82;
    document.getElementById('psVehicles').value = 115;
    document.getElementById('psSpeed').value = 11.5;
    document.getElementById('psWeather').value = 'Clear';
    document.getElementById('psEventType').value = 'None';
    document.getElementById('psHour').value = 9;
  } else if (preset === 'rain') {
    document.getElementById('psMoving').value = 2100;
    document.getElementById('psStartCls').value = 14;
    document.getElementById('psEndCls').value = 16;
    document.getElementById('psEvAtt').value = 950;
    document.getElementById('psOccupancy').value = 85;
    document.getElementById('psVehicles').value = 128;
    document.getElementById('psSpeed').value = 9.5;
    document.getElementById('psWeather').value = 'Heavy Rain';
    document.getElementById('psEventType').value = 'College Fest';
    document.getElementById('psHour').value = 15;
  } else {
    document.getElementById('psMoving').value = 320;
    document.getElementById('psStartCls').value = 2;
    document.getElementById('psEndCls').value = 2;
    document.getElementById('psEvAtt').value = 0;
    document.getElementById('psOccupancy').value = 20;
    document.getElementById('psVehicles').value = 22;
    document.getElementById('psSpeed').value = 29;
    document.getElementById('psWeather').value = 'Clear';
    document.getElementById('psEventType').value = 'None';
    document.getElementById('psHour').value = 20;
  }
  syncStudioSliders();
}

function renderShapHorizontalChart(canvasId, factors) {
  const top = factors.slice(0, 9);
  renderChart(canvasId, {
    type: 'bar',
    data: {
      labels: top.map((f) => `${f.label} (${f.input_value})`),
      datasets: [
        {
          label: 'SHAP Impact',
          data: top.map((f) => f.shap_value),
          backgroundColor: top.map((f) => (f.shap_value >= 0 ? 'rgba(229, 83, 83, 0.85)' : 'rgba(23, 166, 115, 0.85)')),
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { grid: { color: '#E6ECE7' } }, y: { grid: { display: false } } },
    },
  });
}

function renderXaiDriverCards(factors) {
  const container = document.getElementById('xaiDriverCards');
  if (!container) return;
  const pos = factors.filter((f) => f.shap_value > 0);
  const neg = factors.filter((f) => f.shap_value < 0);
  const major = pos[0] || factors[0];
  const secondary = pos[1] || factors[1];
  const protective = neg[0] || factors[factors.length - 1];

  const cardHtml = (title, item, bg, stroke, iconPath) => {
    if (!item) return '';
    const sign = item.shap_value >= 0 ? `+${item.shap_value.toFixed(3)}` : item.shap_value.toFixed(3);
    return `
      <div class="xai-driver-card">
        <div class="xai-driver-icon" style="background:${bg};color:${stroke};">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">${iconPath}</svg>
        </div>
        <div>
          <div class="muted-xs" style="font-weight:700;text-transform:uppercase;">${title}</div>
          <strong style="font-size:13.5px;display:block;margin:2px 0;">${escapeHtml(item.label)}</strong>
          <div class="muted-xs">${escapeHtml(item.input_value)} • SHAP <strong style="color:${stroke};">${sign}</strong> (${item.relative_influence_pct}%)</div>
        </div>
      </div>
    `;
  };

  container.innerHTML =
    cardHtml('Major Factor', major, 'rgba(229,83,83,0.13)', '#E55353', '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>') +
    cardHtml('Secondary Factor', secondary, 'rgba(245,166,35,0.15)', '#B45309', '<circle cx="12" cy="12" r="10"/>') +
    cardHtml('Protective Factor', protective, 'rgba(23,166,115,0.14)', '#17A673', '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>');
}

function populateXaiView(mode, label, score, roadName, shap, payload) {
  if (payload) {
    document.getElementById('xaiModelMode').value = mode;
    if (payload.road_id) document.getElementById('xaiRoad').value = payload.road_id;
  }
  document.getElementById('xaiSumClass').innerHTML = `<span class="badge ${badgeClassForLevel(label)}" style="font-size:14px;padding:5px 12px;">${escapeHtml(label)}</span>`;
  document.getElementById('xaiSumScore').textContent = mode === 'schedule' ? `${score} peds` : `${score} / 100`;
  document.getElementById('xaiSumRoad').textContent = roadName;
  document.getElementById('xaiSumMethod').textContent = shap.explanation_method;
  document.getElementById('xaiNarrativeText').textContent = shap.narrative;

  renderXaiDriverCards(shap.factors);
  renderShapHorizontalChart('xaiLocalChart', shap.factors);

  const glob = (shap.global_importance || []).slice(0, 9);
  renderChart('xaiGlobalChart', {
    type: 'bar',
    data: {
      labels: glob.map((g) => g.label),
      datasets: [{ label: 'Importance (%)', data: glob.map((g) => g.share_pct), backgroundColor: '#123C32', borderRadius: 5 }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
}

async function runDedicatedXaiExplanation() {
  const btn = document.getElementById('xaiExplainBtn');
  btn.disabled = true;
  btn.textContent = 'Computing...';
  const mode = document.getElementById('xaiModelMode').value;
  const payload = {
    mode,
    road_id: document.getElementById('xaiRoad').value,
    vehicle_count: Number(document.getElementById('xaiVehicles').value),
    pedestrian_count: Number(document.getElementById('xaiPedestrians').value),
    occupancy: Number(document.getElementById('xaiOccupancy').value),
    average_speed: Number(document.getElementById('xaiSpeed').value),
    weather: document.getElementById('xaiWeather').value,
    visibility: document.getElementById('xaiWeather').value === 'Heavy Rain' ? 230 : 780,
    hour: 9,
    day_of_week: 2,
    active_classes: 26,
    starting_classes: 18,
    ending_classes: 14,
    enrolled_students_moving: 1650,
    event_attendance: 450,
    event_type: 'College Fest',
  };
  try {
    const res = await apiRequest('/api/explain', { method: 'POST', body: JSON.stringify(payload) });
    populateXaiView(mode, res.prediction.label, res.prediction.score, res.prediction.road_name, res.explanation, payload);
    showToast('SHAP explanation updated.', 'success');
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Compute SHAP';
  }
}

function initPredictionModules() {
  ['psMoving', 'psStartCls', 'psEndCls', 'psEvAtt', 'psOccupancy', 'psVehicles', 'psSpeed'].forEach((id) => {
    document.getElementById(id).addEventListener('input', syncStudioSliders);
  });

  document.getElementById('predictionStudioForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('psRunBtn');
    const out = document.getElementById('predictionStudioOutput');
    btn.disabled = true;
    btn.textContent = 'Running Campus ML...';

    const roadId = document.getElementById('psRoad').value;
    const moving = Number(document.getElementById('psMoving').value);
    const startCls = Number(document.getElementById('psStartCls').value);
    const endCls = Number(document.getElementById('psEndCls').value);
    const evAtt = Number(document.getElementById('psEvAtt').value);
    const occ = Number(document.getElementById('psOccupancy').value);
    const veh = Number(document.getElementById('psVehicles').value);
    const spd = Number(document.getElementById('psSpeed').value);
    const weather = document.getElementById('psWeather').value;
    const evType = document.getElementById('psEventType').value;
    const hour = Number(document.getElementById('psHour').value);
    const vis = Number(document.getElementById('psVisibility').value);

    try {
      const [schedRes, trafRes] = await Promise.all([
        apiRequest('/api/campus/schedule/predict', {
          method: 'POST',
          body: JSON.stringify({
            road_id: roadId,
            hour,
            active_classes: startCls + endCls,
            starting_classes: startCls,
            ending_classes: endCls,
            enrolled_students_moving: moving,
            event_attendance: evAtt,
            event_type: evType,
            weather,
          }),
        }),
        apiRequest('/api/traffic/predict', {
          method: 'POST',
          body: JSON.stringify({
            road_id: roadId,
            vehicle_count: veh,
            pedestrian_count: Math.min(400, Math.round(moving * 0.12)),
            average_speed: spd,
            occupancy: occ,
            weather,
            visibility: vis,
            hour,
            day_of_week: 2,
          }),
        }),
      ]);

      document.getElementById('psOpenXaiBtn').classList.remove('hidden');
      const horizons = schedRes.horizons || [];
      const od = schedRes.building_od_demand || [];

      out.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px;">
          <div>
            <span class="badge ${badgeClassForLevel(schedRes.crowd_level)}" style="font-size:13px;padding:5px 12px;">Crowd: ${escapeHtml(schedRes.crowd_level)}</span>
            <span class="badge ${badgeClassForLevel(trafRes.traffic_level)}" style="font-size:13px;padding:5px 12px;margin-left:6px;">Traffic: ${escapeHtml(trafRes.traffic_level)}</span>
          </div>
          <span class="muted-xs">${escapeHtml(schedRes.synthetic_disclosure)}</span>
        </div>

        <div class="gauge-grid">
          <div class="gauge-card">
            <div class="muted-xs" style="font-weight:700;margin-bottom:4px;">PATH UTILIZATION (15m)</div>
            <div class="gauge-wrap">
              <canvas id="psCrowdGauge"></canvas>
              <div class="gauge-center-label"><strong id="psCrowdNum">0%</strong><span class="muted-xs">${schedRes.expected_pedestrian_demand} peds</span></div>
            </div>
          </div>
          <div class="gauge-card">
            <div class="muted-xs" style="font-weight:700;margin-bottom:4px;">CONGESTION SCORE</div>
            <div class="gauge-wrap">
              <canvas id="psTrafficGauge"></canvas>
              <div class="gauge-center-label"><strong id="psTrafficNum">0</strong><span class="muted-xs">/ 100</span></div>
            </div>
          </div>
        </div>

        <div class="xai-compact-banner">
          <strong>SHAP Schedule Driver:</strong> ${escapeHtml(schedRes.shap_explanation.narrative)}
        </div>

        <div class="grid-2" style="margin-bottom:0;">
          <div class="chart-wrap sm"><canvas id="psHorizonChart"></canvas></div>
          <div class="chart-wrap sm"><canvas id="psOdChart"></canvas></div>
        </div>
      `;

      renderGaugeChart('psCrowdGauge', Math.min(100, schedRes.capacity_utilization_pct), colorForScore(schedRes.capacity_utilization_pct));
      renderGaugeChart('psTrafficGauge', trafRes.congestion_score, colorForScore(trafRes.congestion_score));
      animateNumber('psCrowdNum', schedRes.capacity_utilization_pct, '%', 1);
      animateNumber('psTrafficNum', trafRes.congestion_score, '', 1);

      renderChart('psHorizonChart', {
        type: 'bar',
        data: {
          labels: horizons.map((h) => `+${h.horizon_min} min`),
          datasets: [
            {
              label: 'Predicted Pedestrian Demand',
              data: horizons.map((h) => h.expected_pedestrian_demand),
              backgroundColor: ['#17A673', '#123C32', '#F5A623'],
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false }, title: { display: true, text: '5 / 15 / 30-Min Crowd Forecast' } },
        },
      });

      renderChart('psOdChart', {
        type: 'bar',
        data: {
          labels: od.map((o) => `${o.from.split(' ')[0]} → ${o.to.split(' ')[0]}`),
          datasets: [{ label: 'Moving Students', data: od.map((o) => o.demand), backgroundColor: '#123C32', borderRadius: 5 }],
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false }, title: { display: true, text: 'Building-to-Building Demand' } },
        },
      });

      populateXaiView('schedule', schedRes.crowd_level, schedRes.expected_pedestrian_demand, schedRes.road_name, schedRes.shap_explanation, { road_id: roadId });
      showToast('Multi-horizon schedule mobility forecast ready.', 'success');
    } catch (err) {
      out.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
      showToast(err.message, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Run Schedule & Traffic ML';
    }
  });

  document.getElementById('xaiExplainBtn').addEventListener('click', runDedicatedXaiExplanation);
}
