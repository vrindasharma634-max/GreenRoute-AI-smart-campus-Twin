/**
 * GreenRoute AI - Unified Native Google Maps + Leaflet OSM Fallback Engine
 *
 * Uses official `google.maps.Map` + `google.maps.TrafficLayer` directly
 * (avoiding GoogleMutant hidden-tab / MutationObserver issues), with seamless
 * fallback to Leaflet + OpenStreetMap when `mode === 'osm'` or auth fails.
 */

window.GreenRoute = window.GreenRoute || {};
window.GreenRoute.mapEngines = window.GreenRoute.mapEngines || {};

function isNativeGoogleMapsAvailable() {
  return Boolean(!window.__gmAuthFailed && window.google && window.google.maps && typeof window.google.maps.Map === 'function');
}

class CampusMapEngine {
  constructor(containerId, options = {}) {
    this.containerId = containerId;
    this.el = document.getElementById(containerId);
    this.center = options.center || [28.5455, 77.1925];
    this.zoom = options.zoom || 16;
    this.mode = options.mode || 'traffic';
    this.interactive = options.interactive !== false;

    this.backend = null; // 'google' | 'leaflet'
    this.gmap = null;
    this.gTrafficLayer = null;
    this.gInfoWindow = null;

    this.lmap = null;
    this.lLayerGroups = {};

    // Logical layers store { polylines: [], markers: [], lastDefs: [] }
    this.layers = {};

    if (this.el) {
      this._initBackend(this.mode);
      window.GreenRoute.mapEngines[containerId] = this;
    }
  }

  _initBackend(mode) {
    this.mode = mode;
    const useGoogle = mode !== 'osm' && isNativeGoogleMapsAvailable();

    // Cleanly tear down previous backend if switching between Google <-> Leaflet
    if (useGoogle && this.backend !== 'google') {
      this._destroyLeaflet();
      this._initGoogle();
    } else if (!useGoogle && this.backend !== 'leaflet') {
      this._destroyGoogle();
      this._initLeaflet();
    } else if (useGoogle && this.backend === 'google') {
      this._applyGoogleMode(mode);
    }
  }

  _initGoogle() {
    this.el.innerHTML = '';
    this.backend = 'google';
    this.gmap = new google.maps.Map(this.el, {
      center: { lat: this.center[0], lng: this.center[1] },
      zoom: this.zoom,
      mapTypeId: this.mode === 'hybrid' ? 'hybrid' : 'roadmap',
      disableDefaultUI: !this.interactive,
      zoomControl: this.interactive,
      mapTypeControl: false,
      streetViewControl: false,
      fullscreenControl: this.interactive,
      clickableIcons: true,
    });
    this.gTrafficLayer = new google.maps.TrafficLayer();
    this.gInfoWindow = new google.maps.InfoWindow();
    this._applyGoogleMode(this.mode);
  }

  _applyGoogleMode(mode) {
    if (!this.gmap) return;
    this.gmap.setMapTypeId(mode === 'hybrid' ? 'hybrid' : 'roadmap');
    if (this.gTrafficLayer) {
      this.gTrafficLayer.setMap(mode === 'traffic' ? this.gmap : null);
    }
  }

  _destroyGoogle() {
    if (this.gTrafficLayer) this.gTrafficLayer.setMap(null);
    this.gTrafficLayer = null;
    this.gInfoWindow = null;
    this.gmap = null;
    if (this.el) this.el.innerHTML = '';
  }

  _initLeaflet() {
    this.el.innerHTML = '';
    this.backend = 'leaflet';
    this.lmap = L.map(this.el, {
      zoomControl: this.interactive,
      attributionControl: this.interactive,
    }).setView(this.center, this.zoom);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; OpenStreetMap',
    }).addTo(this.lmap);
    this.lLayerGroups = {};
  }

  _destroyLeaflet() {
    if (this.lmap) {
      this.lmap.remove();
      this.lmap = null;
    }
    this.lLayerGroups = {};
  }

  setMode(mode) {
    const savedDefs = {};
    Object.keys(this.layers).forEach((k) => {
      savedDefs[k] = (this.layers[k].defs || []).slice();
      this.clearLayer(k);
    });
    this._initBackend(mode);
    Object.keys(savedDefs).forEach((k) => {
      savedDefs[k].forEach((d) => {
        if (d.kind === 'polyline') this.addPolyline(k, d.coords, d.opts);
        else if (d.kind === 'marker') this.addCircleMarker(k, d.latlng, d.opts);
      });
    });
  }

  setView(center, zoom) {
    if (!Array.isArray(center) || center.length < 2) return;
    this.center = [Number(center[0]), Number(center[1])];
    if (zoom != null) this.zoom = zoom;
    if (this.backend === 'google' && this.gmap) {
      this.gmap.setCenter({ lat: this.center[0], lng: this.center[1] });
      if (zoom != null) this.gmap.setZoom(this.zoom);
    } else if (this.backend === 'leaflet' && this.lmap) {
      this.lmap.setView(this.center, this.zoom);
    }
  }

  fitBounds(coords) {
    if (!coords || !coords.length) return;
    if (this.backend === 'google' && this.gmap) {
      const bounds = new google.maps.LatLngBounds();
      coords.forEach((pt) => bounds.extend({ lat: Number(pt[0]), lng: Number(pt[1]) }));
      this.gmap.fitBounds(bounds, 45);
    } else if (this.backend === 'leaflet' && this.lmap) {
      this.lmap.fitBounds(coords, { padding: [45, 45] });
    }
  }

  invalidateSize() {
    if (this.backend === 'google' && this.gmap) {
      google.maps.event.trigger(this.gmap, 'resize');
      this.gmap.setCenter({ lat: this.center[0], lng: this.center[1] });
    } else if (this.backend === 'leaflet' && this.lmap) {
      this.lmap.invalidateSize();
    }
  }

  _ensureLayer(name) {
    if (!this.layers[name]) {
      this.layers[name] = { items: [], defs: [] };
    }
    if (this.backend === 'leaflet' && this.lmap && !this.lLayerGroups[name]) {
      this.lLayerGroups[name] = L.layerGroup().addTo(this.lmap);
    }
    return this.layers[name];
  }

  clearLayer(name) {
    const entry = this.layers[name];
    if (!entry) return;
    if (this.backend === 'google') {
      entry.items.forEach((item) => item.setMap(null));
    } else if (this.backend === 'leaflet' && this.lLayerGroups[name]) {
      this.lLayerGroups[name].clearLayers();
    }
    entry.items = [];
    entry.defs = [];
  }

  addPolyline(layerName, coords, opts = {}) {
    if (!coords || coords.length < 2) return null;
    const entry = this._ensureLayer(layerName);
    entry.defs.push({ kind: 'polyline', coords, opts });

    const color = opts.color || '#17A673';
    const weight = opts.weight || 5;
    const opacity = opts.opacity ?? 0.9;

    if (this.backend === 'google' && this.gmap) {
      const path = coords.map((pt) => ({ lat: Number(pt[0]), lng: Number(pt[1]) }));
      const lineOpts = {
        path,
        map: this.gmap,
        strokeColor: color,
        strokeWeight: weight,
        strokeOpacity: opts.dashed ? 0 : opacity,
        zIndex: opts.zIndex || 10,
      };
      if (opts.dashed) {
        lineOpts.icons = [
          {
            icon: { path: 'M 0,-1 0,1', strokeOpacity: opacity, strokeColor: color, scale: Math.max(2, weight * 0.55) },
            offset: '0',
            repeat: '12px',
          },
        ];
      }
      const poly = new google.maps.Polyline(lineOpts);
      if (opts.tooltip) {
        poly.addListener('mouseover', (e) => {
          this.gInfoWindow.setContent(`<div style="font-size:12px;color:#17231F;">${opts.tooltip}</div>`);
          this.gInfoWindow.setPosition(e.latLng);
          this.gInfoWindow.open(this.gmap);
        });
        poly.addListener('mouseout', () => this.gInfoWindow.close());
      }
      if (opts.onClick) {
        poly.addListener('click', opts.onClick);
      }
      entry.items.push(poly);
      return poly;
    }

    if (this.backend === 'leaflet' && this.lmap) {
      const poly = L.polyline(coords, {
        color,
        weight,
        opacity,
        dashArray: opts.dashed ? '6, 6' : null,
      }).addTo(this.lLayerGroups[layerName]);
      if (opts.tooltip) poly.bindTooltip(opts.tooltip);
      if (opts.onClick) poly.on('click', opts.onClick);
      entry.items.push(poly);
      return poly;
    }
    return null;
  }

  addCircleMarker(layerName, latlng, opts = {}) {
    if (!latlng || latlng.length < 2) return null;
    const entry = this._ensureLayer(layerName);
    entry.defs.push({ kind: 'marker', latlng, opts });

    const lat = Number(latlng[0]);
    const lng = Number(latlng[1]);
    const radius = opts.radius || 6;
    const fillColor = opts.fillColor || '#123C32';
    const strokeColor = opts.strokeColor || '#FFFFFF';
    const strokeWeight = opts.strokeWeight ?? 2;
    const fillOpacity = opts.fillOpacity ?? 0.95;

    if (this.backend === 'google' && this.gmap) {
      const marker = new google.maps.Marker({
        position: { lat, lng },
        map: this.gmap,
        zIndex: opts.zIndex || 20,
        icon: {
          path: google.maps.SymbolPath.CIRCLE,
          scale: radius,
          fillColor,
          fillOpacity,
          strokeColor,
          strokeWeight,
        },
      });
      if (opts.tooltip) {
        marker.addListener('mouseover', () => {
          this.gInfoWindow.setContent(`<div style="font-size:12px;color:#17231F;">${opts.tooltip}</div>`);
          this.gInfoWindow.open(this.gmap, marker);
        });
        marker.addListener('mouseout', () => {
          if (!opts.popupHtml) this.gInfoWindow.close();
        });
      }
      marker.addListener('click', () => {
        if (opts.popupHtml || opts.tooltip) {
          this.gInfoWindow.setContent(`<div style="font-size:12.5px;color:#17231F;">${opts.popupHtml || opts.tooltip}</div>`);
          this.gInfoWindow.open(this.gmap, marker);
        }
        if (opts.onClick) opts.onClick();
      });
      entry.items.push(marker);
      return marker;
    }

    if (this.backend === 'leaflet' && this.lmap) {
      const marker = L.circleMarker([lat, lng], {
        radius,
        fillColor,
        color: strokeColor,
        weight: strokeWeight,
        fillOpacity,
      }).addTo(this.lLayerGroups[layerName]);
      if (opts.tooltip) marker.bindTooltip(opts.tooltip);
      if (opts.popupHtml) marker.bindPopup(opts.popupHtml);
      if (opts.onClick) marker.on('click', opts.onClick);
      entry.items.push(marker);
      return marker;
    }
    return null;
  }
}

window.handleGoogleMapsFallback = function () {
  Object.values(window.GreenRoute.mapEngines || {}).forEach((eng) => {
    if (eng && typeof eng.setMode === 'function') {
      eng.setMode('osm');
    }
  });
  if (typeof showToast === 'function') {
    showToast('Google Maps key error — switched to OpenStreetMap tiles.', 'info');
  }
};
