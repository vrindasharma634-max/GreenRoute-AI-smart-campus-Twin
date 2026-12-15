/**
 * GreenRoute AI - Smart Campus Parking Dashboard
 */

async function loadParkingAreas() {
  try {
    const res = await apiRequest('/api/parking/areas');
    const areas = res.areas || [];
    window.GreenRoute.parkingAreas = areas;

    const totalCap = areas.reduce((acc, a) => acc + a.total_spaces, 0);
    const totalOcc = areas.reduce((acc, a) => acc + a.current_occupied, 0);
    const totalAvail = Math.max(0, totalCap - totalOcc);
    const pct = totalCap ? ((totalOcc / totalCap) * 100).toFixed(1) : '0.0';

    document.getElementById('pkTotalKpi').textContent = totalCap;
    document.getElementById('pkOccKpi').textContent = totalOcc;
    document.getElementById('pkAvailKpi').textContent = totalAvail;
    document.getElementById('pkPctKpi').textContent = `${pct}%`;

    const grid = document.getElementById('parkingAreasGrid');
    grid.innerHTML = areas
      .map((a) => {
        const barColor = a.occupancy_pct >= 85 ? '#E55353' : a.occupancy_pct >= 65 ? '#F5A623' : '#17A673';
        return `
          <div class="parking-zone-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:12px;">${escapeHtml(a.area_id)}</strong>
              <span class="badge ${badgeClassForLevel(a.parking_status)}">${escapeHtml(a.parking_status)}</span>
            </div>
            <div style="font-weight:600;font-size:13px;">${escapeHtml(a.area_name)}</div>
            <div class="progress-track">
              <div class="progress-fill" style="width:${a.occupancy_pct}%;background:${barColor};"></div>
            </div>
            <div style="display:flex;justify-content:space-between;" class="muted-xs tabular">
              <span>${a.available_spaces} free / ${a.total_spaces}</span>
              <strong>${a.occupancy_pct}%</strong>
            </div>
          </div>
        `;
      })
      .join('');

    const select = document.getElementById('pkArea');
    if (select && !select.options.length) {
      select.innerHTML = areas
        .map((a) => `<option value="${a.area_id}">${escapeHtml(a.area_name)} (${a.total_spaces})</option>`)
        .join('');
      select.addEventListener('change', () => {
        const chosen = window.GreenRoute.parkingAreas.find((x) => x.area_id === select.value);
        if (chosen) {
          document.getElementById('pkTotal').value = chosen.total_spaces;
          document.getElementById('pkOccupied').value = chosen.current_occupied;
          document.getElementById('pkHistPct').value = chosen.occupancy_pct;
        }
      });
    }

    const hours = Array.from({ length: 24 }, (_, i) => `${String(i).padStart(2, '0')}:00`);
    const palette = ['#123C32', '#17A673', '#F5A623', '#2563EB', '#E55353'];
    renderChart('parkingTrendChart', {
      type: 'line',
      data: {
        labels: hours,
        datasets: areas.map((a, idx) => {
          const mapByHr = {};
          (a.hourly_trend || []).forEach((pt) => { mapByHr[pt.hour] = pt.avg_occ_pct; });
          return {
            label: a.area_name,
            data: hours.map((_, h) => mapByHr[h] ?? null),
            borderColor: palette[idx % palette.length],
            tension: 0.35,
            borderWidth: 2,
            pointRadius: 1.5,
          };
        }),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 100, title: { display: true, text: 'Occupancy (%)' } } },
      },
    });
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function initParkingModule() {
  document.getElementById('parkingPredictForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('pkSubmitBtn');
    const out = document.getElementById('parkingPredictResult');
    btn.disabled = true;
    btn.textContent = 'Forecasting...';

    const payload = {
      area_id: document.getElementById('pkArea').value,
      total_spaces: Number(document.getElementById('pkTotal').value),
      current_occupied: Number(document.getElementById('pkOccupied').value),
      hour: Number(document.getElementById('pkHour').value),
      day_of_week: Number(document.getElementById('pkDow').value),
      historical_occupancy_pct: Number(document.getElementById('pkHistPct').value),
      weather: document.getElementById('pkWeather').value,
    };

    try {
      const res = await apiRequest('/api/parking/predict', {
        method: 'POST',
        body: JSON.stringify(payload),
      });

      const color = res.predicted_future_occupancy_pct >= 85 ? '#E55353' : res.predicted_future_occupancy_pct >= 65 ? '#F5A623' : '#17A673';
      out.innerHTML = `
        <div class="alert alert-info" style="margin-bottom:0;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong>+1h Forecast: ${res.predicted_future_occupancy_pct}%</strong>
            <span class="badge ${badgeClassForLevel(res.parking_status)}">${escapeHtml(res.parking_status)}</span>
          </div>
          <div class="progress-track" style="margin-bottom:6px;">
            <div class="progress-fill" style="width:${res.predicted_future_occupancy_pct}%;background:${color};"></div>
          </div>
          <div class="muted-xs">${res.predicted_future_available} spaces projected free • ${escapeHtml(res.recommendation)}</div>
        </div>
      `;
      loadParkingAreas();
      showToast('Parking +1h forecast updated.', 'success');
    } catch (err) {
      out.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
      showToast(err.message, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Predict +1h Occupancy';
    }
  });
}
