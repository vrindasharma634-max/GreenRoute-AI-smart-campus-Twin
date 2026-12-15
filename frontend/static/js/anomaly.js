/**
 * GreenRoute AI - Anomaly Detection Monitoring (Visual Charts + Slide-Over Drawer)
 */

let latestAnomalyRows = [];

function fillAnomalySample(kind) {
  if (kind === 'outlier') {
    document.getElementById('anVehicles').value = 165;
    document.getElementById('anPedestrians').value = 250;
    document.getElementById('anSpeed').value = 4.5;
    document.getElementById('anOccupancy').value = 95;
    document.getElementById('anVisibility').value = 220;
    document.getElementById('anHour').value = 13;
  } else {
    document.getElementById('anVehicles').value = 32;
    document.getElementById('anPedestrians').value = 40;
    document.getElementById('anSpeed').value = 26;
    document.getElementById('anOccupancy').value = 28;
    document.getElementById('anVisibility').value = 900;
    document.getElementById('anHour').value = 11;
  }
}

function openAnomalyDrawer(record) {
  const drawer = document.getElementById('anomalyDrawer');
  const body = document.getElementById('anomalyDrawerBody');
  body.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <strong style="font-size:15px;">${escapeHtml(record.road_name)}</strong>
      <span class="badge ${badgeClassForLevel(record.severity)}">${escapeHtml(record.severity)}</span>
    </div>
    <div class="alert ${record.is_anomaly ? 'alert-danger' : 'alert-info'}" style="margin-bottom:14px;">
      <strong>${escapeHtml(record.anomaly_type)}</strong><br/>
      ${escapeHtml(record.explanation)}
    </div>
    <div class="table-wrap">
      <table>
        <tbody>
          <tr><th>Timestamp</th><td class="tabular">${escapeHtml(record.timestamp)}</td></tr>
          <tr><th>Anomaly Score</th><td class="tabular"><strong>${Number(record.anomaly_score).toFixed(4)}</strong></td></tr>
          <tr><th>Vehicles</th><td class="tabular">${record.vehicle_count}</td></tr>
          <tr><th>Pedestrians</th><td class="tabular">${record.pedestrian_count}</td></tr>
          <tr><th>Average Speed</th><td class="tabular">${record.average_speed} km/h</td></tr>
          <tr><th>Road Occupancy</th><td class="tabular">${record.occupancy}%</td></tr>
          <tr><th>Source</th><td>${escapeHtml(record.source || 'isolation_forest')}</td></tr>
        </tbody>
      </table>
    </div>
  `;
  drawer.classList.remove('hidden');
}

async function loadAnomalyHistory() {
  const params = new URLSearchParams();
  const roadId = document.getElementById('anFilterRoad').value;
  const severity = document.getElementById('anFilterSeverity').value;
  const type = document.getElementById('anFilterType').value;

  if (roadId) params.set('road_id', roadId);
  if (severity) params.set('severity', severity);
  if (type) params.set('anomaly_type', type);

  const tbody = document.getElementById('anomalyHistoryBody');
  try {
    const res = await apiRequest(`/api/anomaly/history?${params.toString()}`);
    latestAnomalyRows = res.records || [];
    const sum = res.summary || {};
    const sevMap = sum.severity_distribution || {};

    document.getElementById('anomTotalKpi').textContent = sum.anomaly_count ?? 0;
    document.getElementById('anomCritKpi').textContent = sevMap.Critical || 0;
    document.getElementById('anomHighKpi').textContent = sevMap.High || 0;
    document.getElementById('anomNormKpi').textContent = sum.normal_count ?? 0;

    // 1. Severity Donut Chart
    const sevKeys = ['Normal', 'Moderate', 'High', 'Critical'];
    renderChart('anomSeverityChart', {
      type: 'doughnut',
      data: {
        labels: sevKeys,
        datasets: [
          {
            data: sevKeys.map((k) => sevMap[k] || 0),
            backgroundColor: ['#17A673', '#F5A623', '#F97316', '#E55353'],
            borderWidth: 0,
          },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, cutout: '64%' },
    });

    // 2. Timeline Chart
    const tl = sum.timeline || [];
    renderChart('anomTimelineChart', {
      type: 'line',
      data: {
        labels: tl.map((t) => t.date.slice(5)),
        datasets: [
          {
            label: 'Anomalies',
            data: tl.map((t) => t.count),
            borderColor: '#E55353',
            backgroundColor: 'rgba(229, 83, 83, 0.14)',
            fill: true,
            tension: 0.35,
          },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
    });

    // 3. Road-Wise Bar Chart
    const rDist = sum.road_distribution || [];
    renderChart('anomRoadChart', {
      type: 'bar',
      data: {
        labels: rDist.map((r) => r.road_name),
        datasets: [
          {
            label: 'Anomalies',
            data: rDist.map((r) => r.count),
            backgroundColor: '#123C32',
            borderRadius: 4,
          },
        ],
      },
      options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
    });

    if (!latestAnomalyRows.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted" style="text-align:center;padding:20px;">No records match filters.</td></tr>';
      return;
    }

    tbody.innerHTML = latestAnomalyRows
      .map(
        (r, idx) => `
        <tr class="clickable-row" data-idx="${idx}">
          <td class="tabular muted-xs">${escapeHtml(r.timestamp)}</td>
          <td><strong>${escapeHtml(r.road_name)}</strong></td>
          <td>${escapeHtml(r.anomaly_type)}</td>
          <td><span class="badge ${badgeClassForLevel(r.severity)}">${escapeHtml(r.severity)}</span></td>
          <td class="tabular">${Number(r.anomaly_score).toFixed(3)}</td>
          <td class="tabular muted-xs">${r.vehicle_count}v / ${r.average_speed}km/h</td>
        </tr>
      `
      )
      .join('');

    tbody.querySelectorAll('tr.clickable-row').forEach((tr) => {
      tr.addEventListener('click', () => openAnomalyDrawer(latestAnomalyRows[Number(tr.dataset.idx)]));
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6"><div class="alert alert-danger">${escapeHtml(err.message)}</div></td></tr>`;
  }
}

function initAnomalyModule() {
  document.getElementById('closeDrawerBtn').addEventListener('click', () => {
    document.getElementById('anomalyDrawer').classList.add('hidden');
  });
  document.getElementById('anomalyDrawer').addEventListener('click', (e) => {
    if (e.target.id === 'anomalyDrawer') e.target.classList.add('hidden');
  });

  document.getElementById('anomalyDetectForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('anSubmitBtn');
    const out = document.getElementById('anomalyLiveBadgeBox');
    btn.disabled = true;
    btn.textContent = 'Scanning...';

    const payload = {
      road_id: document.getElementById('anRoad').value,
      vehicle_count: Number(document.getElementById('anVehicles').value),
      pedestrian_count: Number(document.getElementById('anPedestrians').value),
      average_speed: Number(document.getElementById('anSpeed').value),
      occupancy: Number(document.getElementById('anOccupancy').value),
      visibility: Number(document.getElementById('anVisibility').value),
      hour: Number(document.getElementById('anHour').value),
    };

    try {
      const res = await apiRequest('/api/anomaly/detect', {
        method: 'POST',
        body: JSON.stringify(payload),
      });

      out.innerHTML = `
        <div class="alert ${res.is_anomaly ? 'alert-danger' : 'alert-info'}" style="margin-bottom:0;display:flex;justify-content:space-between;align-items:center;">
          <div>
            <strong>${escapeHtml(res.status)}</strong><br/>
            <span class="muted-xs">${escapeHtml(res.anomaly_type)} • Score ${res.anomaly_score}</span>
          </div>
          <span class="badge ${badgeClassForLevel(res.severity)}">${escapeHtml(res.severity)}</span>
        </div>
      `;
      loadAnomalyHistory();
      showToast(res.is_anomaly ? 'Anomaly flagged & logged.' : 'Normal pattern confirmed.', res.is_anomaly ? 'error' : 'success');
    } catch (err) {
      out.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
      showToast(err.message, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Detect Anomaly';
    }
  });
}
