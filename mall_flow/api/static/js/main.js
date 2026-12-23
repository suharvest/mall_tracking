/* Mall Flow console — SenseCraft UI strategy c (native JS, no external CDN).
 * Security: every dynamic string is rendered with textContent / DOM APIs; no innerHTML. */
(() => {
  'use strict';

  // ---------------------------------------------------------------- config
  const CFG = {
    framePollMs: 500,        // ~2 FPS per camera
    offlineRetryMs: 3000,    // frame retry interval while a camera returns 404 / errors
    detectionPollMs: 500,
    globalTracksPollMs: 1000,
    healthPollMs: 5000,
    trendSampleMs: 2000,
    trendWindowMs: 180000,   // 3 min window, x axis positioned by sample timestamp
    trackTtlMs: 5000,        // drop tracks whose server snapshot has not advanced
    requestTimeoutMs: 4000,  // AbortController timeout for every HTTP request
    detectionStaleMs: 2500,  // clear overlay boxes when detection timestamp stops advancing
    configRetryMs: 5000,     // retry /api/cameras and /api/floor-layout until both succeed
    frameStaleMs: 3000,      // camera badge -> warning
    frameOfflineMs: 8000,    // camera badge -> danger
    confirmHitStreak: 3,
    latencyWarnMs: 50,
    latencyDangerMs: 150,
    wsMaxBackoffMs: 15000,
    mapImage: '/static/images/floor_plan.png',
    defaultWorld: { minX: 0, minY: 0, width: 30.6, height: 16.2 },
    defaultCanvas: { width: 765, height: 405 },
  };

  // ---------------------------------------------------------------- i18n
  const I18N = {
    zh: {
      'app.title': '多摄像头轨迹融合控制台',
      'app.subtitle': 'YOLO 检测 · Re-ID 特征 · 全局 ID 融合',
      'status.pipeline': '流水线',
      'status.realtime': '实时通道',
      'state.unknown': '未知',
      'state.connecting': '连接中',
      'state.connected': '已连接',
      'state.disconnected': '已断开',
      'state.running': '运行中',
      'state.stopped': '已停止',
      'state.unreachable': '不可达',
      'state.noData': '无数据',
      'state.latencyOk': '延迟正常',
      'state.latencyHigh': '延迟偏高',
      'state.latencyCritical': '延迟过高',
      'kpi.activeTracks': '活跃目标',
      'kpi.confirmed': '已确认轨迹',
      'kpi.located': '有地面坐标',
      'kpi.reidOnly': '纯特征接力',
      'kpi.crossMerges': '跨摄像头合并',
      'kpi.latency': '融合耗时',
      'video.title': '实时视频',
      'video.empty': '未配置摄像头',
      'video.retrying': '摄像头配置加载失败或为空，5 秒后自动重试',
      'video.summary': '{online}/{total} 路在线',
      'video.waiting': '等待画面…',
      'video.noSignal': '无信号',
      'video.disabledHint': '已停用',
      'video.persons': '{n} 人',
      'cam.live': '在线',
      'cam.stale': '延迟',
      'cam.offline': '离线',
      'cam.disabled': '停用',
      'map.title': '楼层轨迹',
      'map.trails': '轨迹线',
      'map.zones': '区域',
      'map.cameras': '摄像头视野',
      'map.overlaps': '融合重叠区',
      'map.trailLength': '轨迹长度',
      'map.clear': '清除轨迹',
      'map.noTargets': '暂无目标',
      'map.reidOnlyHint': '{n} 个目标处于纯 Re-ID 模式，无地面坐标点',
      'map.partialHint': '另有 {n} 个目标无地面坐标（纯特征接力）',
      'map.layoutError': '楼层布局加载失败，使用默认尺寸',
      'zone.hall': '大厅',
      'zone.corridor': '走廊',
      'zone.room': '展厅/房间',
      'zone.escalator': '扶梯区',
      'zone.connector': '连接区',
      'zone.outside': '室外',
      'zone.overlap': '多摄像头重叠区',
      'tracks.title': '全局目标',
      'tracks.id': '全局 ID',
      'tracks.cameras': '摄像头',
      'tracks.position': '位置 (m)',
      'tracks.speed': '速度 (m/s)',
      'tracks.confidence': '置信度',
      'tracks.state': '状态',
      'tracks.empty': '暂无目标',
      'tracks.count': '共 {n} 个',
      'tracks.reidOnly': '纯特征接力',
      'tracks.confirmed': '已确认',
      'tracks.tentative': '待确认',
      'tracks.live': '跟踪中',
      'trend.title': '实时趋势',
      'trend.people': '人数',
      'trend.latency': '融合耗时 (ms)',
      'trend.empty': '采集中…',
      'fusion.title': '融合质量',
      'fusion.processing_time_ms': '单帧融合耗时 (ms)',
      'fusion.active_tracks': '活跃轨迹',
      'fusion.confirmed_tracks': '已确认轨迹',
      'fusion.lost_tracks': '丢失轨迹',
      'fusion.cross_camera_merges': '跨摄像头合并',
      'fusion.lost_reacquisitions': '丢失后重新找回',
      'fusion.tentative_filtered': '过滤的临时轨迹',
      'fusion.cluster_merges': '聚类合并',
      'system.title': '设备与服务',
      'system.api': 'API 服务',
      'system.pipeline': '流水线',
      'system.total_requests': '累计请求',
      'system.active_websockets': 'WebSocket 连接数',
      'system.wsRate': '实时消息 (条/s)',
      'system.lastUpdate': '最近融合更新',
      'system.secondsAgo': '{n} 秒前',
      'system.wsBroadcasts': '累计实时广播',
      'system.latestGlobalTracks': '最近全局目标数',
      'lang.switch': '切换到英文',
    },
    en: {
      'app.title': 'Multi-Camera Track Fusion Console',
      'app.subtitle': 'YOLO detection · Re-ID features · Global ID fusion',
      'status.pipeline': 'Pipeline',
      'status.realtime': 'Realtime',
      'state.unknown': 'Unknown',
      'state.connecting': 'Connecting',
      'state.connected': 'Connected',
      'state.disconnected': 'Disconnected',
      'state.running': 'Running',
      'state.stopped': 'Stopped',
      'state.unreachable': 'Unreachable',
      'state.noData': 'No data',
      'state.latencyOk': 'Latency OK',
      'state.latencyHigh': 'Latency high',
      'state.latencyCritical': 'Latency critical',
      'kpi.activeTracks': 'Active targets',
      'kpi.confirmed': 'Confirmed tracks',
      'kpi.located': 'With floor position',
      'kpi.reidOnly': 'Re-ID only',
      'kpi.crossMerges': 'Cross-camera merges',
      'kpi.latency': 'Fusion latency',
      'video.title': 'Live Video',
      'video.empty': 'No cameras configured',
      'video.retrying': 'Camera config failed to load or is empty, retrying in 5s',
      'video.summary': '{online}/{total} online',
      'video.waiting': 'Waiting for frames…',
      'video.noSignal': 'No signal',
      'video.disabledHint': 'Disabled',
      'video.persons': '{n} persons',
      'cam.live': 'Live',
      'cam.stale': 'Stale',
      'cam.offline': 'Offline',
      'cam.disabled': 'Disabled',
      'map.title': 'Floor Trajectories',
      'map.trails': 'Trails',
      'map.zones': 'Zones',
      'map.cameras': 'Camera FOV',
      'map.overlaps': 'Overlap areas',
      'map.trailLength': 'Trail length',
      'map.clear': 'Clear trails',
      'map.noTargets': 'No targets',
      'map.reidOnlyHint': '{n} target(s) in Re-ID only mode, no floor position',
      'map.partialHint': '{n} more target(s) without floor position (Re-ID only)',
      'map.layoutError': 'Floor layout failed to load, using default size',
      'zone.hall': 'Hall',
      'zone.corridor': 'Corridor',
      'zone.room': 'Showroom / room',
      'zone.escalator': 'Escalator',
      'zone.connector': 'Connector',
      'zone.outside': 'Outside',
      'zone.overlap': 'Multi-camera overlap',
      'tracks.title': 'Global Targets',
      'tracks.id': 'Global ID',
      'tracks.cameras': 'Cameras',
      'tracks.position': 'Position (m)',
      'tracks.speed': 'Speed (m/s)',
      'tracks.confidence': 'Confidence',
      'tracks.state': 'State',
      'tracks.empty': 'No targets',
      'tracks.count': '{n} total',
      'tracks.reidOnly': 'Re-ID Only',
      'tracks.confirmed': 'Confirmed',
      'tracks.tentative': 'Tentative',
      'tracks.live': 'Tracking',
      'trend.title': 'Live Trend',
      'trend.people': 'People',
      'trend.latency': 'Fusion latency (ms)',
      'trend.empty': 'Collecting…',
      'fusion.title': 'Fusion Quality',
      'fusion.processing_time_ms': 'Fusion time per frame (ms)',
      'fusion.active_tracks': 'Active tracks',
      'fusion.confirmed_tracks': 'Confirmed tracks',
      'fusion.lost_tracks': 'Lost tracks',
      'fusion.cross_camera_merges': 'Cross-camera merges',
      'fusion.lost_reacquisitions': 'Lost reacquisitions',
      'fusion.tentative_filtered': 'Tentative filtered',
      'fusion.cluster_merges': 'Cluster merges',
      'system.title': 'Devices & Services',
      'system.api': 'API service',
      'system.pipeline': 'Pipeline',
      'system.total_requests': 'Total requests',
      'system.active_websockets': 'WebSocket clients',
      'system.wsRate': 'Realtime msgs (/s)',
      'system.lastUpdate': 'Last fusion update',
      'system.secondsAgo': '{n}s ago',
      'system.wsBroadcasts': 'Total WS broadcasts',
      'system.latestGlobalTracks': 'Latest global tracks',
      'lang.switch': 'Switch to Chinese',
    },
  };

  function resolveLanguage() {
    const param = new URLSearchParams(window.location.search).get('lang');
    if (param === 'en' || param === 'zh') return param;
    const nav = (navigator.languages && navigator.languages[0]) || navigator.language || '';
    return /^en/i.test(nav) ? 'en' : 'zh';
  }

  let lang = resolveLanguage();

  function t(key, vars) {
    const dict = I18N[lang] || I18N.zh;
    let s = dict[key] != null ? dict[key] : (I18N.zh[key] != null ? I18N.zh[key] : key);
    if (vars) {
      Object.keys(vars).forEach((k) => { s = s.split('{' + k + '}').join(String(vars[k])); });
    }
    return s;
  }

  // ---------------------------------------------------------------- helpers
  const $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const fmt = (v, d = 0) => (isNum(v) ? v.toFixed(d) : '–');

  function el(tag, opts = {}, children = []) {
    const node = document.createElement(tag);
    if (opts.className) node.className = opts.className;
    if (opts.text != null) node.textContent = String(opts.text);
    if (opts.style) Object.assign(node.style, opts.style);
    if (opts.attrs) Object.entries(opts.attrs).forEach(([k, v]) => node.setAttribute(k, v));
    children.forEach((c) => c && node.appendChild(c));
    return node;
  }

  const BADGE_STATES = ['normal', 'warning', 'danger', 'disabled'];
  /** Four-state badge: state ∈ normal|warning|danger|disabled; key is an i18n key. */
  function setBadge(node, state, key, vars) {
    if (!node) return;
    const s = BADGE_STATES.includes(state) ? state : 'disabled';
    node.className = 'sc-status-badge sc-status-' + s;
    if (vars) {
      delete node.dataset.i18n;
      node.textContent = t(key, vars);
    } else {
      node.dataset.i18n = key;
      node.textContent = t(key);
    }
  }
  function badge(state, key) {
    const node = el('span');
    setBadge(node, state, key);
    return node;
  }

  /** Accepts {x,y} | [x,y] | null; returns {x,y} or null. */
  function normalizePos(p) {
    if (!p) return null;
    if (Array.isArray(p) && isNum(p[0]) && isNum(p[1])) return { x: p[0], y: p[1] };
    if (typeof p === 'object' && isNum(p.x) && isNum(p.y)) return { x: p.x, y: p.y };
    return null;
  }

  /** fetch with AbortController timeout; `read` consumes the body inside the same deadline. */
  async function fetchWithTimeout(url, read, timeoutMs = CFG.requestTimeoutMs) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const res = await fetch(url, { cache: 'no-store', signal: ctrl.signal });
      if (!res.ok) throw new Error(url + ' -> ' + res.status);
      return await read(res);
    } finally {
      clearTimeout(timer);
    }
  }
  const getJSON = (url) => fetchWithTimeout(url, (res) => res.json());

  /** Run fn, then schedule the next run only after it settles (no overlapping polls). */
  function pollLoop(ms, fn) {
    const run = async () => {
      try { await fn(); } catch (_) { /* each poller handles its own errors */ }
      setTimeout(run, ms);
    };
    run();
  }

  // Design tokens read from tokens.css so canvas drawing follows the same palette.
  const TOK = {};
  function readTokens() {
    const cs = getComputedStyle(document.documentElement);
    [
      'primary', 'primary-dark', 'primary-active', 'success', 'warning', 'error', 'info',
      'bg-container', 'bg-layout', 'border', 'text', 'text-secondary', 'text-tertiary',
    ].forEach((n) => { TOK[n] = cs.getPropertyValue('--sc-color-' + n).trim(); });
    TOK.font = cs.getPropertyValue('--sc-font-sans').trim() || 'sans-serif';
    TOK.palette = [TOK.primary, TOK.info, TOK.warning, TOK.error, TOK.success, TOK['primary-dark'], TOK['text-secondary'], TOK['primary-active']];
  }
  const ZONE_COLOR = () => ({
    hall: TOK.primary, corridor: TOK.info, room: TOK.warning, escalator: TOK.error,
    connector: TOK['text-secondary'], outside: TOK['text-tertiary'],
  });

  // ---------------------------------------------------------------- state
  const state = {
    cameras: {},
    cameraOrder: [],
    layout: null,
    layoutDegraded: false, // layout fetch failed or backend returned degraded fallback geometry
    camerasReady: false,
    layoutReady: false,
    tiles: {},
    tracks: new Map(),     // gid -> track
    trails: new Map(),     // gid -> [{x,y}]
    hoveredTrackId: null,  // gid hovered on floor canvas for crisp inspectability in dense crowds
    lastFusionSeq: null,   // server seq of the newest applied fusion snapshot (within fusionEpoch)
    fusionInfo: null,
    fusionAppliedAt: 0,    // client ms when the last newer snapshot was applied (freshness clock)
    fusionEpoch: null,     // pipeline epoch from the server; change => pipeline restarted
    retiredEpochs: new Set(),
    health: null,
    healthError: false,
    stats: null,
    ws: null,
    wsState: 'connecting',
    wsBackoff: 1000,
    wsMsgTimes: [],
    toggles: { trails: true, zones: true, cameras: false, overlaps: false },
    trailLength: 60,
    history: [],
    mapImage: null,
  };

  /** Deterministic global_id -> SenseCraft palette color (no per-ID cache). */
  function colorFor(gid) {
    const n = Math.abs(Math.trunc(Number(gid)) || 0);
    return TOK.palette[n % TOK.palette.length];
  }
  /** Fused global IDs are positive; the backend encodes unmapped detections as -local_id. */
  const isGlobalId = (gid) => isNum(gid) && gid > 0;

  // ---------------------------------------------------------------- layout
  function toList(x) {
    if (!x) return [];
    if (Array.isArray(x)) return x.map((v, i) => Object.assign({ id: (v && (v.id || v.name)) || String(i) }, v));
    if (typeof x === 'object') return Object.entries(x).map(([id, v]) => Object.assign({ id }, v));
    return [];
  }
  function shapeToPolygon(obj) {
    if (!obj) return null;
    const shape = obj.polygon || obj.points || obj.rect || obj.area || obj.bounds;
    if (!Array.isArray(shape)) return null;
    if (shape.length === 2 && Array.isArray(shape[0]) && Array.isArray(shape[1])) {
      const [[x1, y1], [x2, y2]] = shape;
      if (![x1, y1, x2, y2].every(isNum)) return null;
      return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
    }
    if (shape.length >= 3 && shape.every((p) => Array.isArray(p) && isNum(p[0]) && isNum(p[1]))) return shape;
    return null;
  }

  /** Supports both the map_info contract and the raw floor_layout.yaml shape ({floor: {dimensions, map_image, zones}}). */
  function normalizeLayout(raw) {
    const root = (raw && raw.floor) || raw || {};
    const mapInfo = root.map_info || (raw && raw.map_info) || null;
    const world = Object.assign({}, CFG.defaultWorld);
    const canvas = Object.assign({}, CFG.defaultCanvas);
    // isNum is strict (typeof number && finite): strings / booleans never pass via coercion.
    const MIN_EXTENT = 1e-3;
    const extentOk = (v) => isNum(v) && v > MIN_EXTENT;
    const present = (v) => v !== undefined && v !== null;
    const isObj = (v) => typeof v === 'object' && v !== null;
    // Geometry rules:
    // - real_world_bounds counts as present whenever the key is not undefined (explicit null included);
    //   dimensions counts as present when not undefined/null.
    // - A present source (real_world_bounds / dimensions) is valid only if all fields are finite
    //   numbers and width/height > 1e-3. Any present-but-invalid source (false, string, tiny extent)
    //   makes geometryValid = false; an invalid real_world_bounds never falls back to dimensions.
    // - At least one source must be present. bounds (origin + size) win over dimensions (size,
    //   origin 0,0); origin and size are never mixed across sources.
    // - geometryValid === false => the whole default geometry (world AND canvas) is used, and the
    //   layout is treated as degraded (keep retrying).
    const hasResolved = Boolean(raw && raw.resolved_bounds !== undefined);
    const b = hasResolved
      ? raw.resolved_bounds
      : (mapInfo ? mapInfo.real_world_bounds : undefined);
    const d = root.dimensions;
    const boundsPresent = b !== undefined;
    const dimsPresent = present(d);
    const boundsOk = boundsPresent && isObj(b) && isNum(b.min_x) && isNum(b.max_x) && isNum(b.min_y) && isNum(b.max_y)
      && extentOk(b.max_x - b.min_x) && extentOk(b.max_y - b.min_y);
    const dimsOk = dimsPresent && isObj(d) && extentOk(d.width) && extentOk(d.height);
    // 若后端已返回有效的单一权威 resolved_bounds，直接采信，不被旧 dimensions 字段干扰
    const geometryValid = (hasResolved && boundsOk)
      || ((boundsPresent || dimsPresent) && (!boundsPresent || boundsOk) && (!dimsPresent || dimsOk));
    if (geometryValid) {
      if (boundsPresent) {
        world.minX = b.min_x; world.minY = b.min_y;
        world.width = b.max_x - b.min_x; world.height = b.max_y - b.min_y;
      } else {
        world.minX = 0; world.minY = 0;
        world.width = d.width; world.height = d.height;
      }
      if (mapInfo && extentOk(mapInfo.width) && extentOk(mapInfo.height)) { canvas.width = mapInfo.width; canvas.height = mapInfo.height; }
      if (root.map_image && extentOk(root.map_image.width) && extentOk(root.map_image.height)) {
        canvas.width = root.map_image.width; canvas.height = root.map_image.height;
      }
    }
    const zones = toList(root.zones || (raw && raw.zones))
      .map((z) => ({ id: z.id, name: z.name || z.id, type: z.type || 'hall', poly: shapeToPolygon(z) }))
      .filter((z) => z.poly);
    const overlaps = toList(root.overlap_regions || (raw && raw.overlap_regions))
      .map((o) => ({ id: o.id, cameras: Array.isArray(o.cameras) ? o.cameras : [], poly: shapeToPolygon(o) }))
      .filter((o) => o.poly);
    return { world, canvas, zones, overlaps, geometryValid, sx: canvas.width / world.width, sy: canvas.height / world.height };
  }

  function toCanvas(x, y) {
    const L = state.layout;
    return [(x - L.world.minX) * L.sx, (y - L.world.minY) * L.sy];
  }

  // ---------------------------------------------------------------- video tiles
  function buildVideoGrid() {
    const grid = $('video-grid');
    grid.replaceChildren();
    state.tiles = {};
    $('video-empty').hidden = state.cameraOrder.length > 0;
    state.cameraOrder.forEach((camId) => {
      const cfg = state.cameras[camId] || {};
      const canvas = el('canvas', { attrs: { width: '640', height: '360' } });
      const nameEl = el('span', { className: 'video-tile-name', text: cfg.name || camId, attrs: { title: camId } });
      const badgeEl = el('span');
      const countEl = el('span', { className: 'video-tile-count sc-tabular' });
      const placeholder = el('div', { className: 'video-tile-placeholder' });
      const tile = el('div', { className: 'video-tile' }, [
        canvas, el('div', { className: 'video-tile-bar' }, [nameEl, badgeEl]), countEl, placeholder,
      ]);
      grid.appendChild(tile);
      state.tiles[camId] = {
        id: camId, enabled: cfg.enabled !== false, canvas, ctx: canvas.getContext('2d'),
        badgeEl, countEl, placeholder, bitmap: null, dets: [], frameInfo: null,
        lastFrameAt: 0, lastFailAt: 0, inflight: false, detEpoch: null, detSeq: null, detAdvancedAt: 0, detError: false,
      };
    });
    refreshCameraBadges();
  }

  function cameraStatus(tile, now) {
    if (!tile.enabled) return ['disabled', 'cam.disabled'];
    const age = now - tile.lastFrameAt;
    if (tile.lastFrameAt && age < CFG.frameStaleMs) return ['normal', 'cam.live'];
    if (tile.lastFrameAt && age < CFG.frameOfflineMs) return ['warning', 'cam.stale'];
    if (!tile.lastFrameAt && !tile.lastFailAt) return ['warning', 'state.connecting'];
    return ['danger', 'cam.offline'];
  }

  function refreshCameraBadges() {
    const now = Date.now();
    let online = 0;
    Object.values(state.tiles).forEach((tile) => {
      const [s, key] = cameraStatus(tile, now);
      if (s === 'normal') online += 1;
      setBadge(tile.badgeEl, s, key);
      let ph = '';
      if (!tile.enabled) ph = t('video.disabledHint');
      else if (!tile.bitmap) ph = tile.lastFailAt ? t('video.noSignal') : t('video.waiting');
      tile.placeholder.textContent = ph;
      tile.placeholder.hidden = !ph;
      tile.countEl.textContent = t('video.persons', { n: tile.dets.length });
    });
    const total = state.cameraOrder.length;
    $('camera-summary').textContent = total ? t('video.summary', { online, total }) : '';
  }

  async function decodeImage(blob) {
    if (window.createImageBitmap) return createImageBitmap(blob);
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = (e) => { URL.revokeObjectURL(url); reject(e); };
      img.src = url;
    });
  }

  async function fetchFrame(tile) {
    if (tile.inflight || !tile.enabled) return;
    tile.inflight = true;
    try {
      const blob = await fetchWithTimeout('/api/cameras/' + encodeURIComponent(tile.id) + '/frame', (res) => {
        if (res.status === 204) return new Blob();
        return res.blob();
      });
      if (!blob.size) {
        tile.lastFailAt = Date.now();
        return;
      }
      const img = await decodeImage(blob);
      if (tile.bitmap && tile.bitmap.close) tile.bitmap.close();
      tile.bitmap = img;
      tile.lastFrameAt = Date.now();
      drawTile(tile);
    } catch (_) {
      tile.lastFailAt = Date.now();
    } finally {
      tile.inflight = false;
    }
  }

  async function frameLoop(tile) {
    for (;;) {
      if (!document.hidden) await fetchFrame(tile);
      const failing = tile.lastFailAt > tile.lastFrameAt;
      await sleep(failing ? CFG.offlineRetryMs : CFG.framePollMs);
    }
  }

  function drawTile(tile) {
    const { canvas, ctx, bitmap } = tile;
    const w = (bitmap && bitmap.width) || (tile.frameInfo && tile.frameInfo.width) || 640;
    const h = (bitmap && bitmap.height) || (tile.frameInfo && tile.frameInfo.height) || 360;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    ctx.fillStyle = TOK.text;
    ctx.fillRect(0, 0, w, h);
    if (bitmap) ctx.drawImage(bitmap, 0, 0, w, h);

    const fw = (tile.frameInfo && tile.frameInfo.width) || w;
    const fh = (tile.frameInfo && tile.frameInfo.height) || h;
    const kx = w / fw;
    const ky = h / fh;
    // Scale stroke/label to the displayed size so labels stay readable after CSS downscaling.
    const k = w / (canvas.clientWidth || w);
    const lw = Math.max(1, Math.round(2 * k));
    const fontPx = Math.round(12 * k);
    ctx.font = '600 ' + fontPx + 'px ' + TOK.font;
    ctx.textBaseline = 'top';

    tile.dets.forEach((d) => {
      if (!Array.isArray(d.bbox) || d.bbox.length < 4 || !d.bbox.every(isNum)) return;
      const [x1, y1, x2, y2] = d.bbox;
      const gid = Number(d.global_id);
      const mapped = isGlobalId(gid);
      const color = mapped ? colorFor(gid) : TOK['text-tertiary'];
      ctx.lineWidth = lw;
      ctx.strokeStyle = color;
      ctx.setLineDash(mapped ? [] : [lw * 3, lw * 2]);
      ctx.strokeRect(x1 * kx, y1 * ky, (x2 - x1) * kx, (y2 - y1) * ky);
      ctx.setLineDash([]);

      let label = mapped ? '#' + gid : 'L' + (d.local_track_id != null ? d.local_track_id : '?');
      if (isNum(d.confidence)) label += ' ' + Math.round(d.confidence * 100) + '%';
      if (mapped && !normalizePos(d.world_position)) label += ' · Re-ID';
      const tw = ctx.measureText(label).width + 8;
      const th = fontPx + 6;
      // 框顶边贴近画面上沿时将标签画在框内顶部，避免被容器边缘裁切
      const ly = (y1 * ky >= th + 2) ? (y1 * ky - th) : Math.min(h - th, y1 * ky + lw);
      ctx.fillStyle = color;
      ctx.fillRect(x1 * kx, ly, tw, th);
      ctx.fillStyle = TOK['bg-container'];
      ctx.fillText(label, x1 * kx + 4, ly + 3);
    });
    if (tile.countEl) tile.countEl.textContent = t('video.persons', { n: tile.dets.length });
  }

  /**
   * New-vs-old is judged by the server's per-camera publish `seq` (scoped by `epoch`), never by the
   * media timestamp, so looping video sources that reset their timestamps cannot freeze the overlay.
   * The client clock only measures how long since seq last advanced.
   */
  async function pollDetections() {
    if (document.hidden) return;
    await Promise.all(Object.values(state.tiles).map(async (tile) => {
      if (!tile.enabled) return;
      try {
        const data = await getJSON('/api/cameras/' + encodeURIComponent(tile.id) + '/detections');
        // Ages are measured at response arrival, so a slow response cannot revive expired boxes.
        const arrivedAt = Date.now();
        const epoch = data && data.epoch;
        const seq = data && data.seq;
        // Packets from a retired epoch are dropped; a new epoch resets this camera's seq watermark.
        if (isEpoch(epoch) && !adoptEpoch(epoch)) throw new Error('retired epoch');
        if (isEpoch(epoch) && tile.detEpoch !== null && epoch !== tile.detEpoch) tile.detSeq = null;
        if (isEpoch(epoch)) tile.detEpoch = epoch;
        const applyPacket = () => {
          tile.dets = Array.isArray(data.global_tracks) ? data.global_tracks : [];
          const fi = data.frame_info || {};
          const fw = isNum(fi.width) ? fi.width : data.frame_width;
          const fh = isNum(fi.height) ? fi.height : data.frame_height;
          tile.frameInfo = isNum(fw) && isNum(fh) && fw > 0 && fh > 0 ? { width: fw, height: fh } : null;
          tile.detError = false;
          drawTile(tile);
        };
        // seq 0 = backend placeholder (no packet yet); only a positive, newer seq advances freshness.
        if (isNum(seq) && seq > 0 && (tile.detSeq == null || seq > tile.detSeq)) {
          tile.detSeq = seq;
          tile.detAdvancedAt = arrivedAt;
          applyPacket();
        } else if (isNum(seq) && seq > 0 && seq === tile.detSeq
          && arrivedAt - tile.detAdvancedAt <= CFG.detectionStaleMs) {
          // Same packet still inside its freshness window: redraw it (global_id mapping may have
          // been refreshed under the same seq, or recovering from a transient failure), but do not
          // extend freshness — detAdvancedAt stays at the time seq last advanced.
          applyPacket();
        }
      } catch (_) {
        // Request failed / timed out / retired epoch: hide boxes now, keep the seq freshness state.
        tile.detError = true;
        if (tile.dets.length) {
          tile.dets = [];
          drawTile(tile);
        }
      }
      if (tile.dets.length && Date.now() - tile.detAdvancedAt > CFG.detectionStaleMs) {
        tile.dets = [];
        drawTile(tile);
      }
    }));
  }

  // ---------------------------------------------------------------- tracks
  function upsertTrack(raw, now) {
    const gid = Number(raw && raw.global_id);
    if (!isNum(gid)) return;
    const prev = state.tracks.get(gid) || { gid, drawX: null, drawY: null };
    const pos = normalizePos(raw.world_position);
    const track = Object.assign(prev, {
      pos,
      vel: raw.velocity && typeof raw.velocity === 'object' ? raw.velocity : prev.vel,
      cameras: Array.isArray(raw.cameras) ? raw.cameras.map(String) : (prev.cameras || []),
      confidence: isNum(raw.confidence) ? raw.confidence : prev.confidence,
      age: isNum(raw.age) ? raw.age : prev.age,
      hitStreak: isNum(raw.hit_streak) ? raw.hit_streak : prev.hitStreak,
      lastSeen: now,
    });
    state.tracks.set(gid, track);
    const hasLocalTrail = state.trails.has(gid);
    let trail = hasLocalTrail ? state.trails.get(gid) : [];
    if (!hasLocalTrail && Array.isArray(raw.trajectory) && raw.trajectory.length > 0) {
      trail = raw.trajectory.map(normalizePos).filter(Boolean).slice(-state.trailLength);
    }
    if (pos) {
      const last = trail[trail.length - 1];
      if (!last || Math.hypot(last.x - pos.x, last.y - pos.y) > 0.02) trail.push({ x: pos.x, y: pos.y });
      while (trail.length > state.trailLength) trail.shift();
    }
    if (trail.length || hasLocalTrail) state.trails.set(gid, trail);
  }

  function removeTrack(gid) {
    const id = Number(gid);
    state.tracks.delete(id);
    state.trails.delete(id);
  }

  const fusionFresh = (now) => state.fusionAppliedAt > 0 && now - state.fusionAppliedAt <= CFG.trackTtlMs;

  /** Expire tracks and fusion telemetry when no newer snapshot arrived within trackTtlMs. */
  function expireTracks(now) {
    state.tracks.forEach((tr, gid) => {
      if (now - tr.lastSeen > CFG.trackTtlMs) removeTrack(gid);
    });
    state.trails.forEach((_, gid) => { if (!state.tracks.has(gid)) state.trails.delete(gid); });
    if (!fusionFresh(now)) state.fusionInfo = null;
  }

  function resetDetectionWatermarks() {
    Object.values(state.tiles).forEach((tile) => { tile.detEpoch = null; tile.detSeq = null; });
  }

  function resetFusionState() {
    state.tracks.clear();
    state.trails.clear();
    state.lastFusionSeq = null;
    state.fusionInfo = null;
    state.fusionAppliedAt = 0;
    resetDetectionWatermarks();
  }

  /** Backend epoch is an opaque, process-unique string (UUID hex); compare only with ===. */
  const isEpoch = (e) => typeof e === 'string' && Boolean(e);

  /**
   * Switch to a new pipeline epoch: retire the current one (late packets from it are dropped)
   * and reset fusion state plus per-camera detection watermarks. Returns false for retired epochs.
   */
  function adoptEpoch(epoch) {
    if (!isEpoch(epoch)) return true;
    if (state.retiredEpochs.has(epoch)) return false;
    if (state.fusionEpoch !== null && epoch !== state.fusionEpoch) {
      state.retiredEpochs.add(state.fusionEpoch);
      if (state.retiredEpochs.size > 16) state.retiredEpochs.delete(state.retiredEpochs.values().next().value);
      resetFusionState();
      // Old pipeline's boxes must not linger while the new one still answers with seq=0 placeholders.
      Object.values(state.tiles).forEach((tile) => {
        tile.dets = [];
        tile.detError = false;
        drawTile(tile);
      });
    }
    state.fusionEpoch = epoch;
    return true;
  }

  /**
   * Single entry point for track snapshots from both WS and REST (/api/global-tracks).
   * Ordering uses the server's monotonic publish `seq` (scoped by `epoch`), not media timestamps.
   * - seq > last: full snapshot. Upsert refreshes lastSeen; IDs absent from global_tracks are
   *   dropped immediately (no lingering until TTL); removals and fusion_info applied.
   * - seq == last: same snapshot via the other channel; only enrich fields of tracks that
   *   already exist (REST carries age/hit_streak/fusion_info), never refresh lastSeen or re-add IDs.
   * - seq <= 0 (server placeholder: no snapshot yet) or seq < last: discarded.
   * Pipeline restart is detected via `epoch`: when a new non-empty epoch appears, fusion state and
   * per-camera detection watermarks are reset and the old epoch is retired, so late packets
   * from it are dropped.
   */
  function ingestSnapshot(snap) {
    if (!snap || typeof snap !== 'object') return;
    if (!adoptEpoch(snap.epoch)) return;
    const seq = snap.seq;
    if (!isNum(seq) || seq <= 0) return;
    const last = state.lastFusionSeq;
    const tracks = Array.isArray(snap.global_tracks) ? snap.global_tracks : [];

    if (last != null && seq === last) {
      tracks.forEach((raw) => {
        const tr = state.tracks.get(Number(raw && raw.global_id));
        if (!tr) return;
        if (isNum(raw.age)) tr.age = raw.age;
        if (isNum(raw.hit_streak)) tr.hitStreak = raw.hit_streak;
      });
      // A repeated (frozen) snapshot must not revive telemetry that expireTracks() already cleared.
      if (fusionFresh(Date.now()) && snap.fusion_info && typeof snap.fusion_info === 'object') state.fusionInfo = snap.fusion_info;
      return;
    }
    if (last != null && seq < last) return;

    state.lastFusionSeq = seq;
    const now = Date.now();
    const present = new Set(tracks.map((tr) => Number(tr && tr.global_id)).filter(isNum));
    Array.from(state.tracks.keys()).forEach((gid) => { if (!present.has(gid)) removeTrack(gid); });
    tracks.forEach((tr) => upsertTrack(tr, now));
    (Array.isArray(snap.removed_tracks) ? snap.removed_tracks : []).forEach(removeTrack);
    if (snap.fusion_info && typeof snap.fusion_info === 'object') state.fusionInfo = snap.fusion_info;
    state.fusionAppliedAt = now;
  }

  async function pollGlobalTracks() {
    if (document.hidden) return;
    try {
      ingestSnapshot(await getJSON('/api/global-tracks'));
    } catch (_) { /* reflected via health badge */ }
  }

  // ---------------------------------------------------------------- websocket
  function connectWS() {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    let ws;
    try {
      ws = new WebSocket(proto + '//' + window.location.host + '/ws');
    } catch (_) {
      scheduleReconnect();
      return;
    }
    state.ws = ws;
    state.wsState = 'connecting';
    renderHeaderBadges();
    ws.onopen = () => {
      state.wsState = 'open';
      state.wsBackoff = 1000;
      renderHeaderBadges();
    };
    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch (_) { return; }
      if (!msg || msg.type !== 'trajectory_update' || !msg.data) return;
      state.wsMsgTimes.push(Date.now());
      ingestSnapshot({
        seq: msg.seq,
        epoch: msg.epoch,
        global_tracks: msg.data.global_tracks,
        removed_tracks: msg.data.removed_tracks,
        fusion_info: msg.data.fusion_info || msg.fusion_info,
      });
    };
    ws.onclose = () => {
      if (state.ws !== ws) return;
      state.wsState = 'closed';
      renderHeaderBadges();
      scheduleReconnect();
    };
    ws.onerror = () => { try { ws.close(); } catch (_) { /* noop */ } };
  }

  function scheduleReconnect() {
    const delay = state.wsBackoff;
    state.wsBackoff = Math.min(state.wsBackoff * 2, CFG.wsMaxBackoffMs);
    setTimeout(connectWS, delay);
  }

  // ---------------------------------------------------------------- health / stats
  async function pollHealth() {
    if (document.hidden) return;
    try {
      state.health = await getJSON('/healthz');
      state.healthError = false;
    } catch (_) {
      state.health = null;
      state.healthError = true;
    }
    try {
      state.stats = await getJSON('/api/stats');
    } catch (_) {
      state.stats = null;
    }
    renderHeaderBadges();
    renderSystem();
  }

  function pipelineState() {
    if (state.healthError) return ['danger', 'state.unreachable'];
    if (!state.health) return ['disabled', 'state.unknown'];
    const p = state.health.services && state.health.services.pipeline;
    if (state.health.ok || p === 'running') return ['normal', 'state.running'];
    return ['danger', 'state.stopped'];
  }

  function renderHeaderBadges() {
    const [ps, pk] = pipelineState();
    setBadge($('pipeline-badge'), ps, pk);
    const ws = { open: ['normal', 'state.connected'], connecting: ['warning', 'state.connecting'], closed: ['danger', 'state.disconnected'] }[state.wsState];
    setBadge($('ws-badge'), ws[0], ws[1]);
  }

  // ---------------------------------------------------------------- panels
  const FUSION_KEYS = [
    ['processing_time_ms', 1], ['active_tracks', 0], ['confirmed_tracks', 0], ['lost_tracks', 0],
    ['cross_camera_merges', 0], ['lost_reacquisitions', 0], ['tentative_filtered', 0], ['cluster_merges', 0],
  ];

  function kvRows(listEl, rows) {
    const frag = document.createDocumentFragment();
    rows.forEach(([label, value]) => {
      frag.appendChild(el('dt', { text: label }));
      const dd = el('dd');
      if (value instanceof Node) dd.appendChild(value); else dd.textContent = value;
      frag.appendChild(dd);
    });
    listEl.replaceChildren(frag);
  }

  function latencyState(ms) {
    if (!isNum(ms)) return ['disabled', 'state.noData'];
    if (ms < CFG.latencyWarnMs) return ['normal', 'state.latencyOk'];
    if (ms < CFG.latencyDangerMs) return ['warning', 'state.latencyHigh'];
    return ['danger', 'state.latencyCritical'];
  }

  function renderFusion() {
    const fi = state.fusionInfo || {};
    kvRows($('fusion-list'), FUSION_KEYS.map(([k, d]) => [t('fusion.' + k), fmt(fi[k], d)]));
    const [s, key] = latencyState(fi.processing_time_ms);
    setBadge($('latency-badge'), s, key);
  }

  function wsRate(now) {
    state.wsMsgTimes = state.wsMsgTimes.filter((ts) => now - ts < 5000);
    return state.wsMsgTimes.length / 5;
  }

  function renderSystem() {
    const now = Date.now();
    const services = (state.health && state.health.services) || {};
    const [ps, pk] = pipelineState();
    const apiBadge = state.healthError ? badge('danger', 'state.unreachable')
      : badge(services.api === 'ok' ? 'normal' : 'disabled', services.api === 'ok' ? 'state.running' : 'state.unknown');
    const rows = [
      [t('system.api'), apiBadge],
      [t('system.pipeline'), badge(ps, pk)],
      [t('system.total_requests'), fmt(state.stats && state.stats.total_requests)],
      [t('system.active_websockets'), fmt(state.stats && state.stats.active_websockets)],
      [t('system.wsRate'), fmt(wsRate(now), 1)],
      [t('system.lastUpdate'), state.fusionAppliedAt ? t('system.secondsAgo', { n: Math.max(0, Math.round((now - state.fusionAppliedAt) / 1000)) }) : '–'],
      [t('system.wsBroadcasts'), fmt(state.stats && state.stats.websocket_broadcasts)],
      [t('system.latestGlobalTracks'), fmt(state.stats && state.stats.latest_global_tracks)],
    ];
    kvRows($('system-list'), rows);
  }

  function trackSnapshot() {
    const list = Array.from(state.tracks.values()).sort((a, b) => a.gid - b.gid);
    const located = list.filter((tr) => tr.pos).length;
    const reidOnly = list.filter((tr) => !tr.pos && isGlobalId(tr.gid)).length;
    return { list, located, reidOnly };
  }

  function renderKpis(snap) {
    const fi = state.fusionInfo || {};
    $('kpi-active').textContent = String(snap.list.length);
    $('kpi-located').textContent = String(snap.located);
    $('kpi-reid').textContent = String(snap.reidOnly);
    const confirmed = isNum(fi.confirmed_tracks) ? fi.confirmed_tracks
      : snap.list.filter((tr) => isNum(tr.hitStreak) && tr.hitStreak >= CFG.confirmHitStreak).length;
    $('kpi-confirmed').textContent = String(confirmed);
    $('kpi-merges').textContent = fmt(fi.cross_camera_merges);
    $('kpi-latency').textContent = fmt(fi.processing_time_ms, 1);
  }

  function renderTracks(snap) {
    const frag = document.createDocumentFragment();
    snap.list.forEach((tr) => {
      const idCell = el('span', { className: 'id-cell' }, [
        el('span', { className: 'id-dot', style: { background: colorFor(tr.gid) } }),
        el('span', { text: '#' + tr.gid }),
      ]);
      const cams = tr.cameras && tr.cameras.length ? tr.cameras.join(', ') : '–';
      let posCell;
      if (tr.pos) posCell = el('span', { text: tr.pos.x.toFixed(2) + ', ' + tr.pos.y.toFixed(2) });
      else if (isGlobalId(tr.gid)) posCell = badge('disabled', 'tracks.reidOnly');
      else posCell = el('span', { text: '–', className: 'muted' });
      const v = tr.vel || {};
      const speed = isNum(v.vx) && isNum(v.vy) && tr.pos ? Math.hypot(v.vx, v.vy).toFixed(2) : '–';
      let st;
      if (isNum(tr.hitStreak)) st = tr.hitStreak >= CFG.confirmHitStreak ? badge('normal', 'tracks.confirmed') : badge('warning', 'tracks.tentative');
      else st = badge('normal', 'tracks.live');
      const cells = [idCell, el('span', { text: cams }), posCell, el('span', { text: speed, className: speed === '–' ? 'muted' : '' }),
        el('span', { text: isNum(tr.confidence) ? Math.round(tr.confidence * 100) + '%' : '–' }), st];
      frag.appendChild(el('tr', {}, cells.map((c) => el('td', {}, [c]))));
    });
    $('tracks-body').replaceChildren(frag);
    $('tracks-empty').hidden = snap.list.length > 0;
    $('tracks-count').textContent = snap.list.length ? t('tracks.count', { n: snap.list.length }) : '';
  }

  function renderMapHint(snap) {
    const hint = $('map-hint');
    let text = '';
    if (!snap.list.length) text = state.layoutDegraded ? '' : t('map.noTargets');
    else if (!snap.located && snap.reidOnly) text = t('map.reidOnlyHint', { n: snap.reidOnly });
    else if (snap.reidOnly) text = t('map.partialHint', { n: snap.reidOnly });
    // Degraded layout stays visible regardless of targets on the map.
    if (state.layoutDegraded) text = text ? t('map.layoutError') + ' · ' + text : t('map.layoutError');
    hint.textContent = text;
    hint.hidden = !text;
  }

  function renderLegend() {
    const types = new Set((state.layout ? state.layout.zones : []).map((z) => z.type));
    const items = ['hall', 'corridor', 'room', 'escalator', 'connector', 'outside'].filter((k) => types.has(k));
    if (state.layout && state.layout.overlaps.length) items.push('overlap');
    $('map-legend').replaceChildren(...items.map((k) => el('span', { className: 'map-legend-item' }, [
      el('span', { className: 'legend-swatch', attrs: { 'data-kind': k } }),
      el('span', { text: t('zone.' + k) }),
    ])));
  }

  // ---------------------------------------------------------------- floor map
  const floorCanvas = () => $('floor-canvas');

  function tracePoly(ctx, poly) {
    ctx.beginPath();
    poly.forEach(([x, y], i) => {
      const [px, py] = toCanvas(x, y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.closePath();
  }

  function drawMap() {
    const L = state.layout;
    const canvas = floorCanvas();
    if (!L || !canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = TOK['bg-container'];
    ctx.fillRect(0, 0, W, H);
    if (state.mapImage) {
      ctx.globalAlpha = 0.85;
      ctx.drawImage(state.mapImage, 0, 0, W, H);
      ctx.globalAlpha = 1;
    }
    const smallFont = '11px ' + TOK.font;

    if (state.toggles.zones) {
      const zc = ZONE_COLOR();
      L.zones.forEach((z) => {
        const color = zc[z.type] || TOK['text-tertiary'];
        tracePoly(ctx, z.poly);
        ctx.globalAlpha = 0.1; ctx.fillStyle = color; ctx.fill();
        ctx.globalAlpha = 0.6; ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.stroke();
        ctx.globalAlpha = 1;
        const [cx, cy] = toCanvas(z.poly[0][0], z.poly[0][1]);
        ctx.font = smallFont; ctx.fillStyle = TOK['text-secondary']; ctx.textBaseline = 'top';
        ctx.fillText(z.name, cx + 4, cy + 4);
      });
    }

    if (state.toggles.cameras) {
      state.cameraOrder.forEach((camId, i) => {
        const poly = shapeToPolygon({ polygon: (state.cameras[camId] || {}).visibility_polygon });
        if (!poly) return;
        const color = TOK.palette[i % TOK.palette.length];
        tracePoly(ctx, poly);
        ctx.globalAlpha = 0.15; ctx.fillStyle = color; ctx.fill();
        ctx.globalAlpha = 0.8; ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.globalAlpha = 1;
        const [cx, cy] = toCanvas(poly[0][0], poly[0][1]);
        ctx.font = '600 ' + smallFont; ctx.fillStyle = color; ctx.textBaseline = 'bottom';
        ctx.fillText(camId, cx + 2, cy - 2);
      });
    }

    if (state.toggles.overlaps) {
      L.overlaps.forEach((o) => {
        tracePoly(ctx, o.poly);
        ctx.globalAlpha = 0.12; ctx.fillStyle = TOK.primary; ctx.fill();
        ctx.globalAlpha = 1; ctx.setLineDash([5, 4]); ctx.strokeStyle = TOK['primary-dark']; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.setLineDash([]);
      });
    }

    if (state.toggles.trails) {
      const maxJumpM = 3.5;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      state.trails.forEach((trail, gid) => {
        if (trail.length < 2) return;
        const isHovered = state.hoveredTrackId === gid;
        const color = colorFor(gid);
        ctx.strokeStyle = color;
        ctx.lineWidth = isHovered ? 3.2 : 2.5;
        const segCount = trail.length - 1;
        for (let i = 0; i < segCount; i += 1) {
          const p0 = trail[i];
          const p1 = trail[i + 1];
          if (Math.hypot(p1.x - p0.x, p1.y - p0.y) > maxJumpM) continue;
          const frac = (i + 1) / segCount; // 0 -> oldest tail, 1 -> newest head
          ctx.globalAlpha = isHovered ? 0.95 : (0.28 + 0.56 * frac);
          const [x0, y0] = toCanvas(p0.x, p0.y);
          const [x1, y1] = toCanvas(p1.x, p1.y);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      });
    }

    const locatedTracks = [];
    state.tracks.forEach((tr) => {
      if (!tr.pos) return;
      const [tx, ty] = toCanvas(tr.pos.x, tr.pos.y);
      if (tr.drawX == null) { tr.drawX = tx; tr.drawY = ty; }
      tr.drawX += (tx - tr.drawX) * 0.25;
      tr.drawY += (ty - tr.drawY) * 0.25;
      locatedTracks.push(tr);
    });

    const dense = locatedTracks.length > 18;
    const isLowConf = (tr) => (isNum(tr.confidence) && tr.confidence < 0.45)
      || (isNum(tr.hitStreak) && tr.hitStreak < CFG.confirmHitStreak);

    // Draw markers first (low-confidence/tentative underneath, confirmed & hovered on top)
    locatedTracks.forEach((tr) => {
      const color = colorFor(tr.gid);
      const hovered = state.hoveredTrackId === tr.gid;
      const low = isLowConf(tr) && !hovered;
      const r = hovered ? 7.5 : (low ? 3.5 : (dense ? 5 : 6.5));
      ctx.globalAlpha = low ? 0.55 : 0.95;
      ctx.beginPath();
      ctx.arc(tr.drawX, tr.drawY, r, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = hovered ? 2.5 : 1.5;
      ctx.strokeStyle = TOK['bg-container'];
      ctx.stroke();
      if (hovered) {
        ctx.beginPath();
        ctx.arc(tr.drawX, tr.drawY, r + 4, 0, Math.PI * 2);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    });

    // Collision-free #ID labels clamped inside canvas bounds (hovered -> multi-cam -> high conf)
    const labelOrder = locatedTracks.slice().sort((a, b) => {
      if (a.gid === state.hoveredTrackId) return -1;
      if (b.gid === state.hoveredTrackId) return 1;
      const mcA = (a.cameras && a.cameras.length > 1) ? 1 : 0;
      const mcB = (b.cameras && b.cameras.length > 1) ? 1 : 0;
      if (mcA !== mcB) return mcB - mcA;
      const cA = isNum(a.confidence) ? a.confidence : 0;
      const cB = isNum(b.confidence) ? b.confidence : 0;
      if (Math.abs(cA - cB) > 0.05) return cB - cA;
      return (b.hitStreak || 0) - (a.hitStreak || 0);
    });

    const placedBoxes = [];
    const pad = 3;
    const lh = 16;
    const margin = 4;
    const overlapsAny = (box) => placedBoxes.some(
      (b) => box.x1 - pad < b.x2 && box.x2 + pad > b.x1 && box.y1 - pad < b.y2 && box.y2 + pad > b.y1,
    );

    ctx.font = '600 11px ' + TOK.font;
    ctx.textBaseline = 'middle';
    labelOrder.forEach((tr) => {
      const hovered = state.hoveredTrackId === tr.gid;
      if (!hovered && dense && isLowConf(tr)) return;
      const confSuffix = hovered && isNum(tr.confidence) ? ' ' + Math.round(tr.confidence * 100) + '%' : '';
      const label = '#' + tr.gid + confSuffix;
      const lw = Math.ceil(ctx.measureText(label).width) + 8;
      const candidates = [
        { x: tr.drawX + 9, y: tr.drawY - lh / 2 },
        { x: tr.drawX - 9 - lw, y: tr.drawY - lh / 2 },
        { x: tr.drawX - lw / 2, y: tr.drawY - 9 - lh },
        { x: tr.drawX - lw / 2, y: tr.drawY + 9 },
      ];
      let chosen = null;
      for (let i = 0; i < candidates.length; i += 1) {
        const x1 = Math.max(margin, Math.min(W - lw - margin, candidates[i].x));
        const y1 = Math.max(margin, Math.min(H - lh - margin, candidates[i].y));
        const box = { x1, y1, x2: x1 + lw, y2: y1 + lh };
        if (hovered || !overlapsAny(box)) {
          chosen = box;
          break;
        }
      }
      if (!chosen) return;
      placedBoxes.push(chosen);
      const color = colorFor(tr.gid);
      ctx.fillStyle = TOK['bg-container'];
      ctx.globalAlpha = hovered ? 0.96 : 0.88;
      ctx.fillRect(chosen.x1, chosen.y1, lw, lh);
      ctx.globalAlpha = 1;
      if (hovered) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.strokeRect(chosen.x1 + 0.5, chosen.y1 + 0.5, lw - 1, lh - 1);
      }
      ctx.fillStyle = color;
      ctx.fillText(label, chosen.x1 + 4, chosen.y1 + lh / 2);
    });
  }

  function renderLoop() {
    if (!document.hidden) drawMap();
    requestAnimationFrame(renderLoop);
  }

  // ---------------------------------------------------------------- trend chart (native canvas)
  function sampleTrend() {
    const now = Date.now();
    const fi = (fusionFresh(now) && state.fusionInfo) || {};
    state.history.push({ t: now, people: state.tracks.size, latency: isNum(fi.processing_time_ms) ? fi.processing_time_ms : null });
    while (state.history.length && now - state.history[0].t > CFG.trendWindowMs) state.history.shift();
    drawTrend();
  }

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    const n = v / p;
    return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
  }

  function drawTrend() {
    const canvas = $('trend-canvas');
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 600;
    const cssH = canvas.clientHeight || 220;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const pad = { l: 32, r: 40, t: 10, b: 22 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const hist = state.history;
    ctx.font = '11px ' + TOK.font;

    if (hist.length < 2) {
      ctx.fillStyle = TOK['text-tertiary'];
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(t('trend.empty'), cssW / 2, cssH / 2);
      ctx.textAlign = 'left';
      return;
    }

    const maxPeople = niceMax(Math.max(1, ...hist.map((p) => p.people)));
    const lat = hist.map((p) => p.latency).filter(isNum);
    const maxLat = niceMax(Math.max(1, ...lat));

    ctx.strokeStyle = TOK.border; ctx.lineWidth = 1;
    ctx.fillStyle = TOK['text-tertiary'];
    for (let i = 0; i <= 4; i += 1) {
      const y = pad.t + (h * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + w, y); ctx.stroke();
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'right'; ctx.fillText(String(Math.round(maxPeople * (1 - i / 4))), pad.l - 6, y);
      ctx.textAlign = 'left'; ctx.fillText(fmt(maxLat * (1 - i / 4), maxLat < 10 ? 1 : 0), pad.l + w + 6, y);
    }
    // x positioned by real sample time inside the window; gaps (e.g. throttled background tab) break the line.
    const now = Date.now();
    const xAt = (p) => pad.l + w - Math.min(1, (now - p.t) / CFG.trendWindowMs) * w;
    const maxGapMs = CFG.trendSampleMs * 2.5;
    ctx.textAlign = 'right'; ctx.textBaseline = 'top';
    ctx.fillText(lang === 'en' ? 'now' : '现在', pad.l + w, pad.t + h + 6);
    ctx.textAlign = 'left';
    ctx.fillText(lang === 'en' ? '-3 min' : '-3 分钟', pad.l, pad.t + h + 6);

    const line = (key, max, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
      let started = false;
      let prevT = null;
      hist.forEach((p) => {
        const v = p[key];
        if (prevT != null && p.t - prevT > maxGapMs) started = false;
        prevT = p.t;
        if (!isNum(v)) { started = false; return; }
        const x = xAt(p);
        const y = pad.t + h - (v / max) * h;
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    line('people', maxPeople, TOK.primary);
    line('latency', maxLat, TOK.info);
  }

  // ---------------------------------------------------------------- periodic UI tick
  function uiTick() {
    expireTracks(Date.now());
    const snap = trackSnapshot();
    renderKpis(snap);
    renderTracks(snap);
    renderMapHint(snap);
    renderFusion();
    refreshCameraBadges();
  }

  function rerenderAll() {
    uiTick();
    renderLegend();
    renderSystem();
    renderHeaderBadges();
    drawTrend();
    Object.values(state.tiles).forEach(drawTile);
  }

  function applyI18n() {
    document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
    document.querySelectorAll('[data-i18n]').forEach((node) => { node.textContent = t(node.dataset.i18n); });
    document.title = t('app.title');
    const btn = $('lang-toggle');
    btn.textContent = lang === 'zh' ? 'EN' : '中文';
    btn.setAttribute('aria-label', t('lang.switch'));
    btn.title = t('lang.switch');
  }

  function setLanguage(next) {
    lang = next === 'en' ? 'en' : 'zh';
    const url = new URL(window.location.href);
    url.searchParams.set('lang', lang);
    window.history.replaceState(null, '', url.toString());
    applyI18n();
    rerenderAll();
  }

  // ---------------------------------------------------------------- controls
  function bindControls() {
    $('lang-toggle').addEventListener('click', () => setLanguage(lang === 'zh' ? 'en' : 'zh'));
    document.querySelectorAll('[data-toggle]').forEach((btn) => {
      const key = btn.dataset.toggle;
      btn.setAttribute('aria-pressed', String(!!state.toggles[key]));
      btn.addEventListener('click', () => {
        state.toggles[key] = !state.toggles[key];
        btn.setAttribute('aria-pressed', String(state.toggles[key]));
      });
    });
    const range = $('trail-length');
    state.trailLength = Number(range.value) || 60;
    range.addEventListener('input', () => {
      state.trailLength = Number(range.value) || 60;
      state.trails.forEach((trail) => { while (trail.length > state.trailLength) trail.shift(); });
    });
    $('clear-trails').addEventListener('click', () => {
      state.trails.forEach((_, gid) => state.trails.set(gid, []));
    });
    const canvas = floorCanvas();
    if (canvas) {
      canvas.addEventListener('mousemove', (ev) => {
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const mx = (ev.clientX - rect.left) * (canvas.width / rect.width);
        const my = (ev.clientY - rect.top) * (canvas.height / rect.height);
        let bestId = null;
        let bestDist = 14;
        state.tracks.forEach((tr) => {
          if (tr.drawX == null || tr.drawY == null) return;
          const d = Math.hypot(tr.drawX - mx, tr.drawY - my);
          if (d < bestDist) { bestDist = d; bestId = tr.gid; }
        });
        state.hoveredTrackId = bestId;
      });
      canvas.addEventListener('mouseleave', () => { state.hoveredTrackId = null; });
    }
    window.addEventListener('resize', drawTrend);
  }


  // ---------------------------------------------------------------- boot
  function loadMapImage(url) {
    if (typeof url !== 'string' || !url.startsWith('/static/images/')) return;
    if (state.mapImageUrl === url) return;
    state.mapImageUrl = url;
    const img = new Image();
    img.onload = () => {
      if (state.mapImageUrl === url) state.mapImage = img;
    };
    img.src = url;
  }

  function applyLayout(raw) {
    state.layout = normalizeLayout(raw);
    const canvas = floorCanvas();
    canvas.width = state.layout.canvas.width;
    canvas.height = state.layout.canvas.height;
    const mapUrl = raw && raw.map_image && typeof raw.map_image.url === 'string'
      ? raw.map_image.url
      : null;
    if (mapUrl) loadMapImage(mapUrl);
    renderLegend();
  }

  /**
   * Loads cameras and floor layout; whichever part failed (or returned no cameras) is retried
   * every configRetryMs until both are initialised. Each part is applied once, on first success.
   */
  async function loadConfig() {
    if (!state.camerasReady) {
      try {
        const data = await getJSON('/api/cameras');
        const cams = data && data.cameras && typeof data.cameras === 'object' ? data.cameras : {};
        if (Object.keys(cams).length) {
          state.cameras = cams;
          state.cameraOrder = Object.keys(cams);
          state.camerasReady = true;
          buildVideoGrid();
          Object.values(state.tiles).forEach((tile) => { frameLoop(tile); });
        }
      } catch (_) { /* retried below */ }
    }
    if (!state.layoutReady) {
      try {
        const layout = await getJSON('/api/floor-layout');
        applyLayout(layout);
        // degraded = backend fallback geometry: render it, but keep retrying for the real layout.
        const degraded = !!(layout && layout.degraded === true) || !state.layout.geometryValid;
        state.layoutReady = !degraded;
        state.layoutDegraded = degraded;
      } catch (_) {
        state.layoutDegraded = true;
      }
    }
    const videoEmpty = $('video-empty');
    if (!state.camerasReady) {
      videoEmpty.dataset.i18n = 'video.retrying';
      videoEmpty.textContent = t('video.retrying');
      videoEmpty.hidden = false;
    }
    if (!state.camerasReady || !state.layoutReady) setTimeout(loadConfig, CFG.configRetryMs);
  }

  async function init() {
    readTokens();
    applyI18n();
    bindControls();
    renderHeaderBadges();
    applyLayout(null); // default floor geometry so the map renders before config arrives
    loadMapImage(CFG.mapImage);
    await loadConfig();

    pollLoop(CFG.detectionPollMs, pollDetections);
    pollLoop(CFG.globalTracksPollMs, pollGlobalTracks);
    pollLoop(CFG.healthPollMs, pollHealth);
    pollLoop(CFG.trendSampleMs, sampleTrend);
    pollLoop(1000, () => { uiTick(); renderSystem(); });
    connectWS();
    requestAnimationFrame(renderLoop);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
