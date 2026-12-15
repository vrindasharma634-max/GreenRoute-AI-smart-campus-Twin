/**
 * GreenRoute AI - Campus Mobility Scenario Lab
 */

function syncLabLabels() {
  document.getElementById('labPedMultVal').textContent = `${document.getElementById('labPedMult').value}x`;
  document.getElementById('labVehMultVal').textContent = `${document.getElementById('labVehMult').value}x`;
  document.getElementById('labEvVal').textContent = document.getElementById('labEvAtt').value;
}

function applyLabPresetUI(preset) {
  document.getElementById('labPreset').value = preset;
  if (preset === 'main_gate_closure') {
    document.getElementById('labPedMult').value = 1.2;
    document.getElementById('labVehMult').value = 1.4;
    document.getElementById('labEvAtt').value = 0;
    document.getElementById('labWeather').value = 'Clear';
  } else if (preset === 'college_fest') {
    document.getElementById('labPedMult').value = 1.8;
    document.getElementById('labVehMult').value = 1.5;
    document.getElementById('labEvAtt').value = 1200;
    document.getElementById('labWeather').value = 'Clear';
  } else if (preset === 'examination_crowd') {
    document.getElementById('labPedMult').value = 1.6;
    document.getElementById('labVehMult').value = 1.2;
    document.getElementById('labEvAtt').value = 700;
    document.getElementById('labWeather').value = 'Clear';
  } else if (preset === 'rain') {
    document.getElementById('labPedMult').value = 0.9;
    document.getElementById('labVehMult').value = 1.3;
    document.getElementById('labEvAtt').value = 0;
    document.getElementById('labWeather').value = 'Heavy Rain';
  } else {
    document.getElementById('labPedMult').value = 1.5;
    document.getElementById('labVehMult').value = 1.3;
    document.getElementById('labEvAtt').value = 300;
    document.getElementById('labWeather').value = 'Clear';
  }
  syncLabLabels();
}

function initSimulatorModule() {
  ['labPedMult', 'labVehMult', 'labEvAtt'].forEach((id) => {
    document.getElementById(id).addEventListener('input', syncLabLabels);
  });

  document.querySelectorAll('#labPresetChips .preset-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('#labPresetChips .preset-chip').forEach((c) => c.classList.remove('active'));
      chip.classList.add('active');
      applyLabPresetUI(chip.dataset.preset);
    });
  });

  document.getElementById('scenarioLabForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('labRunBtn');
    const out = document.getElementById('scenarioLabOutput');
    btn.disabled = true;
    btn.textContent = 'Simulating Campus...';

    const payload = {
      preset: document.getElementById('labPreset').value,
      road_id: document.getElementById('labRoad').value,
      pedestrian_multiplier: Number(document.getElementById('labPedMult').value),
      vehicle_multiplier: Number(document.getElementById('labVehMult').value),
      event_attendance: Number(document.getElementById('labEvAtt').value),
      hour: Number(document.getElementById('labHour').value),
      weather: document.getElementById('labWeather').value,
    };

    try {
      const res = await apiRequest('/api/campus/scenario-lab/run', {
        method: 'POST',
        body: JSON.stringify(payload),
      });

      const b = res.baseline;
      const m = res.modified;
      const d = res.deltas;

      out.innerHTML = `
        <div class="xai-compact-banner" style="margin-bottom:12px;">
          <strong>${escapeHtml(res.scenario_title)}:</strong> ${escapeHtml(res.simulation_note)}
        </div>

        <div class="grid-3" style="margin-bottom:12px;">
          <div class="kpi-card" style="background:var(--bg-canvas);">
            <div class="kpi-label">Avg Congestion</div>
            <div class="kpi-mid">
              <span class="kpi-value">${m.avg_congestion}</span>
              <span class="badge ${d.congestion_delta > 0 ? 'badge-severe' : 'badge-low'}">${d.congestion_delta >= 0 ? '+' : ''}${d.congestion_delta}</span>
            </div>
            <div class="muted-xs">Baseline: ${b.avg_congestion}</div>
          </div>
          <div class="kpi-card" style="background:var(--bg-canvas);">
            <div class="kpi-label">Avg Safety Risk</div>
            <div class="kpi-mid">
              <span class="kpi-value">${m.avg_risk}</span>
              <span class="badge ${d.risk_delta > 0 ? 'badge-severe' : 'badge-low'}">${d.risk_delta >= 0 ? '+' : ''}${d.risk_delta}</span>
            </div>
            <div class="muted-xs">Baseline: ${b.avg_risk}</div>
          </div>
          <div class="kpi-card" style="background:var(--bg-canvas);">
            <div class="kpi-label">Avg Ped Demand</div>
            <div class="kpi-mid">
              <span class="kpi-value">${m.avg_ped_demand}</span>
              <span class="badge ${d.ped_demand_delta > 0 ? 'badge-high' : 'badge-low'}">${d.ped_demand_delta >= 0 ? '+' : ''}${d.ped_demand_delta}</span>
            </div>
            <div class="muted-xs">Baseline: ${b.avg_ped_demand}</div>
          </div>
        </div>

        <div class="chart-wrap sm" style="margin-bottom:12px;"><canvas id="labImpactChart"></canvas></div>

        ${
          res.alternative_route
            ? `<div class="alert alert-info" style="margin-bottom:10px;">
                 <strong>Recommended Detour Route:</strong> ${escapeHtml(res.alternative_route.segments.map((s) => s.road_name).join(' → '))}
                 (${res.alternative_route.distance_m} m, Walk ~${res.alternative_route.walking_time_min} min)
               </div>`
            : ''
        }

        <div class="feed-list">
          ${res.recommendations.map((rec) => `<div class="feed-item"><strong>Action:</strong> <span>${escapeHtml(rec)}</span></div>`).join('')}
        </div>
      `;

      const topAffected = res.affected_pathways.slice(0, 6);
      renderChart('labImpactChart', {
        type: 'bar',
        data: {
          labels: topAffected.map((p) => p.road_name),
          datasets: [
            { label: 'Baseline Congestion', data: topAffected.map((p) => p.base_congestion), backgroundColor: '#94A3B8', borderRadius: 4 },
            { label: 'Simulated Congestion', data: topAffected.map((p) => p.mod_congestion), backgroundColor: '#123C32', borderRadius: 4 },
          ],
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 100 } } },
      });

      showToast('Campus scenario simulation completed.', 'success');
    } catch (err) {
      out.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
      showToast(err.message, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Run Campus Simulation';
    }
  });
}
