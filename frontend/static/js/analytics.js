/**
 * GreenRoute AI - Analytics, Subtabs (Trends / Parking / Anomalies) & Model Metrics
 */

function _analyticsQueryParams() {
  const p = new URLSearchParams();
  const r = document.getElementById('anlRoad').value;
  const d = document.getElementById('anlDate').value;
  const tp = document.getElementById('anlPeriod').value;
  const lv = document.getElementById('anlLevel').value;
  if (r) p.set('road_id', r);
  if (d) p.set('date', d);
  if (tp) p.set('time_period', tp);
  if (lv) p.set('traffic_level', lv);
  return p.toString();
}

async function loadAnalytics() {
  try {
    const qs = _analyticsQueryParams();
    const data = await apiRequest(`/api/analytics?${qs}`);

    const dateSel = document.getElementById('anlDate');
    if (dateSel.options.length <= 1 && data.available_dates) {
      data.available_dates.forEach((dt) => {
        const opt = document.createElement('option');
        opt.value = dt;
        opt.textContent = dt;
        dateSel.appendChild(opt);
      });
    }

    renderChart('anlHourlyChart', {
      type: 'line',
      data: {
        labels: data.hourly_trends.map((h) => `${String(h.hour).padStart(2, '0')}:00`),
        datasets: [
          {
            label: 'Avg Congestion',
            data: data.hourly_trends.map((h) => h.avg_congestion),
            borderColor: '#123C32',
            backgroundColor: 'rgba(18, 60, 50, 0.10)',
            fill: true,
            tension: 0.35,
          },
          {
            label: 'Avg Risk',
            data: data.hourly_trends.map((h) => h.avg_risk),
            borderColor: '#E55353',
            tension: 0.35,
          },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 100 } } },
    });

    const freqMap = {};
    (data.congestion_frequency || []).forEach((x) => { freqMap[x.traffic_level] = x.count; });
    const lvls = ['Low', 'Medium', 'High', 'Severe'];
    renderChart('anlDistDonut', {
      type: 'doughnut',
      data: {
        labels: lvls,
        datasets: [{ data: lvls.map((l) => freqMap[l] || 0), backgroundColor: ['#17A673', '#F5A623', '#F97316', '#E55353'], borderWidth: 0 }],
      },
      options: { responsive: true, maintainAspectRatio: false, cutout: '65%' },
    });

    renderChart('anlRoadChart', {
      type: 'bar',
      data: {
        labels: data.road_comparison.map((r) => r.road_id),
        datasets: [
          { label: 'Congestion', data: data.road_comparison.map((r) => r.avg_congestion), backgroundColor: '#123C32', borderRadius: 4 },
          { label: 'Risk', data: data.road_comparison.map((r) => r.avg_risk), backgroundColor: '#F5A623', borderRadius: 4 },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 100 } } },
    });

    renderChart('anlParkingChart', {
      type: 'bar',
      data: {
        labels: (data.parking_comparison || []).map((p) => p.area_id),
        datasets: [
          { label: 'Avg Occupancy (%)', data: (data.parking_comparison || []).map((p) => p.avg_occupancy_pct), backgroundColor: '#17A673', borderRadius: 4 },
          { label: 'Peak Occupancy (%)', data: (data.parking_comparison || []).map((p) => p.peak_occupancy_pct), backgroundColor: '#F5A623', borderRadius: 4 },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 100 } } },
    });
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function renderConfusionMatrixCard(title, labels, matrix) {
  return `
    <div class="card" style="background:var(--bg-canvas);">
      <h4 style="margin:0 0 10px;font-size:13px;">${escapeHtml(title)}</h4>
      <div class="table-wrap">
        <table class="cm-table">
          <thead><tr><th>True \\ Pred</th>${labels.map((l) => `<th>${escapeHtml(l)}</th>`).join('')}</tr></thead>
          <tbody>
            ${matrix
              .map(
                (row, rIdx) => `
                <tr>
                  <th>${escapeHtml(labels[rIdx])}</th>
                  ${row.map((val, cIdx) => `<td class="${rIdx === cIdx ? 'cm-diag' : ''}">${val}</td>`).join('')}
                </tr>
              `
              )
              .join('')}
          </tbody>
        </table>
      </div>
    </div>
  `;
}

async function loadModelMetrics() {
  try {
    const rep = await apiRequest('/api/model/metrics');
    if (!rep || !rep.models) return;

    document.getElementById('evalStrategySubtitle').textContent =
      `${rep.validation_strategy} • ${rep.split_info.traffic_train_rows} train / ${rep.split_info.traffic_test_rows} test`;

    const tc = rep.models.traffic_classifier;
    const cr = rep.models.congestion_regressor;
    const rc = rep.models.risk_classifier;
    const ad = rep.models.anomaly_detector;
    const sd = rep.models.schedule_demand_regressor;

    document.getElementById('modelMetricsGrid').innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Traffic XGB</div><div class="kpi-value">${(tc.metrics.accuracy * 100).toFixed(1)}%</div><span class="kpi-trend up-good">F1 ${tc.metrics.f1_weighted}</span></div>
      <div class="kpi-card"><div class="kpi-label">Congestion RF</div><div class="kpi-value">R² ${cr.metrics.r2}</div><span class="kpi-trend up-good">MAE ${cr.metrics.mae}</span></div>
      <div class="kpi-card"><div class="kpi-label">Risk RF</div><div class="kpi-value">${(rc.metrics.accuracy * 100).toFixed(1)}%</div><span class="kpi-trend up-warn">AUC ${rc.metrics.roc_auc_ovr_weighted}</span></div>
      <div class="kpi-card"><div class="kpi-label">Schedule RF</div><div class="kpi-value">${sd ? 'R² ' + sd.metrics.r2 : '—'}</div><span class="kpi-trend up-good">${sd ? 'MAE ' + sd.metrics.mae : ''}</span></div>
      <div class="kpi-card"><div class="kpi-label">Isolation Forest</div><div class="kpi-value">AUC ${ad.metrics.roc_auc}</div><span class="kpi-trend up-good">Unsupervised</span></div>
    `;

    document.getElementById('confusionMatricesWrap').innerHTML =
      renderConfusionMatrixCard('Traffic Level Classifier (XGBoost)', tc.metrics.labels, tc.metrics.confusion_matrix) +
      renderConfusionMatrixCard('Road Risk Classifier (Random Forest)', rc.metrics.labels, rc.metrics.confusion_matrix);
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function initAnalyticsSubtabs() {
  document.querySelectorAll('#analyticsSubtabs .btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.subtab;
      document.querySelectorAll('#analyticsSubtabs .btn').forEach((b) => {
        b.className = b === btn ? 'btn btn-primary btn-sm' : 'btn btn-secondary btn-sm';
      });
      ['trends', 'parking', 'anomalies'].forEach((tab) => {
        document.getElementById(`subtab-${tab}`).classList.toggle('hidden', tab !== target);
      });
      if (target === 'parking') loadParkingAreas();
      if (target === 'anomalies') loadAnomalyHistory();
    });
  });
}

function exportAnalyticsCSV() {
  const qs = _analyticsQueryParams();
  window.location.href = `/api/analytics/export?${qs}`;
  showToast('Downloading CSV analytics report...', 'info');
}
