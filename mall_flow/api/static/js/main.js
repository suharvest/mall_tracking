// Mall Flow 前端JavaScript

class MallFlowApp {
    constructor() {
        this.websocket = null;
        this.cameras = {};
        
        // 轨迹和跟踪对象管理
        this.trajectories = {}; // { global_id: { points: [], color: '...' } }
        this.personTracks = {}; // { global_id: { x, y, targetX, targetY, lastUpdate: timestamp } }
        this.latest_frames = {}; // { camera_id: { timestamp, frame, width, height } }
        
        this.maxTrajectoryLength = 50;
        this.maxTotalTracks = 100;  // 限制同时跟踪的最大人数
        this.inactiveTrackTimeout = 30000; // 30秒后清理不活跃轨迹
        this.showHeatmap = false;
        this.charts = {};
        this.lastStatsUpdate = 0;  // 限制统计更新频率
        this.statsUpdateInterval = 10000; // 10秒更新一次，降低服务器负载 // 5秒更新一次统计
        this.frameUpdateInterval = 500; // 500ms更新一次视频帧 (2 FPS) - 降低频率
        this.lastFrameUpdate = {}; // 记录每个摄像头的最后更新时间
        this.maxConcurrentRequests = 1; // 限制并发请求数
        
        // Canvas相关
        this.mapCanvas = null;
        this.mapCtx = null;
        this.videoCanvases = {}; // { cameraId: { videoCanvas, videoCtx, overlayCanvas, overlayCtx, tracks: [] } }
        
        // 布局信息
        this.floorLayout = null;
        
        this.init();
    }
    
    async init() {
        console.log('🚀 初始化Mall Flow应用');
        
        // 初始化DOM元素
        this.initDOMElements();
        
        // 加载配置
        await this.loadConfig();
        
        // 初始化WebSocket
        this.initWebSocket();
        
        // 初始化图表
        this.initCharts();
        
        // 绑定事件
        this.bindEvents();
        
        // 开始渲染循环
        this.startRenderLoop();
        
        // 开始获取视频帧 - 延迟启动，等待系统稳定
        setTimeout(() => {
            this.startVideoLoop();
        }, 2000);
        
        // 定期执行内存清理
        setInterval(() => {
            this.performMemoryCleanup();
        }, 60000); // 每分钟清理一次
        
        // WebSocket心跳检测
        this.startWebSocketHeartbeat();
    }
    
    initDOMElements() {
        this.mapCanvas = document.getElementById('trajectory-map');
        this.mapCtx = this.mapCanvas.getContext('2d');
        
        // 设置canvas分辨率
        const rect = this.mapCanvas.getBoundingClientRect();
        this.mapCanvas.width = rect.width * 2;
        this.mapCanvas.height = rect.height * 2;
        this.mapCtx.scale(2, 2);
    }
    
    async loadConfig() {
        try {
            // 加载摄像头配置
            const camerasResponse = await fetch('/api/cameras');
            const camerasData = await camerasResponse.json();
            this.cameras = camerasData.cameras;
            
            // 加载楼层布局
            const layoutResponse = await fetch('/api/floor-layout');
            this.floorLayout = await layoutResponse.json();
            
            console.log('✅ 配置加载完成:', { cameras: Object.keys(this.cameras).length, layout: this.floorLayout });
            
            // 初始化视频流
            this.initVideoStreams();
            
        } catch (error) {
            console.error('❌ 配置加载失败:', error);
        }
    }
    
    initVideoStreams() {
        const videoGrid = document.getElementById('video-grid');
        videoGrid.innerHTML = '';
        
        // 限制同时显示的摄像头数量
        const maxCameras = 6;
        let cameraCount = 0;
        
        Object.entries(this.cameras).forEach(([cameraId, config]) => {
            if (cameraCount >= maxCameras) {
                console.warn(`⚠️ 达到最大摄像头数量限制 (${maxCameras}), 跳过 ${cameraId}`);
                return;
            }
            cameraCount++;
            const videoContainer = document.createElement('div');
            videoContainer.className = 'video-stream';
            
            // 用于显示视频帧的Canvas
            const videoCanvas = document.createElement('canvas');
            videoCanvas.width = 640;
            videoCanvas.height = 480;
            videoCanvas.id = `video-${cameraId}`;

            // 用于绘制检测框的Overlay Canvas
            const overlayCanvas = document.createElement('canvas');
            overlayCanvas.width = 640;
            overlayCanvas.height = 480;
            overlayCanvas.id = `overlay-${cameraId}`;
            overlayCanvas.className = 'overlay-canvas';
            
            const titleOverlay = document.createElement('div');
            titleOverlay.className = 'video-overlay';
            titleOverlay.textContent = cameraId;
            
            videoContainer.appendChild(videoCanvas);
            videoContainer.appendChild(overlayCanvas);
            videoContainer.appendChild(titleOverlay);
            videoGrid.appendChild(videoContainer);
            
            this.videoCanvases[cameraId] = {
                videoCanvas: videoCanvas,
                videoCtx: videoCanvas.getContext('2d'),
                overlayCanvas: overlayCanvas,
                overlayCtx: overlayCanvas.getContext('2d'),
                tracks: [],
                sourceWidth: null,
                sourceHeight: null
            };
        });
    }
    
    initWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        
        console.log('🔌 连接WebSocket:', wsUrl);
        
        // 如果已有连接，先关闭
        if (this.websocket && this.websocket.readyState === WebSocket.OPEN) {
            this.websocket.close();
        }
        
        try {
            this.websocket = new WebSocket(wsUrl);
            
            // 添加调试信息
            console.log('📊 当前摄像头配置:', this.cameras);
            
            this.websocket.onopen = () => {
                console.log('✅ WebSocket连接成功');
                this.updateConnectionStatus(true);
                this.websocketReconnectAttempts = 0;
            };
            
            this.websocket.onmessage = (event) => {
                try {
                    const message = JSON.parse(event.data);
                    this.handleWebSocketMessage(message);
                } catch (error) {
                    console.error('❌ WebSocket消息解析失败:', error);
                }
            };
            
            this.websocket.onclose = (event) => {
                console.log('🔌 WebSocket连接关闭', event.code, event.reason);
                this.updateConnectionStatus(false);
                
                // 防止无限重连
                if (this.reconnectTimeout) {
                    clearTimeout(this.reconnectTimeout);
                }
                
                // 指数退避重连策略，但限制最大尝试次数
                this.websocketReconnectAttempts = (this.websocketReconnectAttempts || 0) + 1;
                
                if (this.websocketReconnectAttempts <= 10) {
                    const delay = Math.min(3000 * Math.pow(1.2, this.websocketReconnectAttempts - 1), 15000);
                    console.log(`⏱️ ${delay/1000}秒后重连 (第${this.websocketReconnectAttempts}次尝试)`);
                    
                    this.reconnectTimeout = setTimeout(() => {
                        this.initWebSocket();
                    }, delay);
                } else {
                    console.error('❌ WebSocket重连失败，停止尝试');
                }
            };
            
            this.websocket.onerror = (error) => {
                console.error('❌ WebSocket错误:', error);
                this.updateConnectionStatus(false);
            };
        } catch (error) {
            console.error('❌ WebSocket创建失败:', error);
            setTimeout(() => this.initWebSocket(), 5000);
        }
    }
    
    handleWebSocketMessage(message) {
        switch (message.type) {
            case 'analytics_update':
                this.updateAnalyticsData(message.data);
                break;
            case 'world_trajectory_update':
                this.updateWorldTrajectories(message.data);
                break;
            case 'pong':
                // 收到pong响应，取消超时定时器
                if (this.pongTimeout) {
                    clearTimeout(this.pongTimeout);
                    this.pongTimeout = null;
                }
                console.log('🏓 收到WebSocket pong响应');
                break;
            default:
                // console.log('📨 未知消息类型:', message.type);
        }
    }
    
    updateAnalyticsData(data) {
        if (!data) return;
        
        // 更新统计信息
        if (data.metrics) {
            document.getElementById('total-people').textContent = data.metrics.total_people || 0;
            document.getElementById('active-tracks').textContent = data.metrics.active_tracks || 0;
        }
        
        // 更新热点区域
        if (data.hotspots) {
            this.updateHotspots(data.hotspots);
        }
        
        // 更新驻留事件
        if (data.residence_events) {
            this.updateResidenceEvents(data.residence_events);
        }
        
        // 更新图表
        if (data.metrics) {
            this.updateFlowChart(data.metrics);
        }
    }
    
    updateWorldTrajectories(data) {
        if (!data.positions) return;

        const now = Date.now();
        data.positions.forEach(pos => {
            const { global_id, x, y } = pos;
            if (!this.personTracks[global_id]) {
                // 如果是新出现的轨迹，直接设置位置
                this.personTracks[global_id] = { x, y, targetX: x, targetY: y, lastUpdate: now, active: true };
            } else {
                // 更新目标位置以供平滑动画使用
                this.personTracks[global_id].targetX = x;
                this.personTracks[global_id].targetY = y;
                this.personTracks[global_id].lastUpdate = now;
                this.personTracks[global_id].active = true;
            }
        });
    }
    
    updateVideoFrame(cameraId, frameData) {
        const videoData = this.videoCanvases[cameraId];
        if (!videoData) return;

        const img = new Image();
        img.onload = () => {
            const { videoCanvas, videoCtx } = videoData;
            videoCtx.drawImage(img, 0, 0, videoCanvas.width, videoCanvas.height);
            // 清理图像对象，防止内存泄露
            img.onload = null;
            img.onerror = null;
            // 立即释放图像资源
            URL.revokeObjectURL(img.src);
            img.src = '';
        };
        img.onerror = () => {
            // 错误处理，同样清理资源
            img.onload = null;
            img.onerror = null;
            img.src = '';
        };
        // 使用Blob代替data URL以减少内存使用
        const byteCharacters = atob(frameData);
        const byteNumbers = new Array(byteCharacters.length);
        for (let i = 0; i < byteCharacters.length; i++) {
            byteNumbers[i] = byteCharacters.charCodeAt(i);
        }
        const byteArray = new Uint8Array(byteNumbers);
        const blob = new Blob([byteArray], {type: 'image/jpeg'});
        img.src = URL.createObjectURL(blob);
    }
    
    drawVideoOverlays() {
        Object.entries(this.videoCanvases).forEach(([cameraId, videoData]) => {
            const { overlayCanvas, overlayCtx, tracks, sourceWidth, sourceHeight } = videoData;
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

            if (!tracks || !sourceWidth || !sourceHeight) return;
            
            // 调试信息 - 更详细
            if (tracks.length > 0) {
                console.log(`🎯 绘制检测框 [${cameraId}]: ${tracks.length} 个轨迹`);
                console.log(`   - Canvas: ${overlayCanvas.width}x${overlayCanvas.height}`);
                console.log(`   - Source: ${sourceWidth}x${sourceHeight}`);
                console.log(`   - 第一个轨迹bbox: [${tracks[0].bbox?.join(', ') || 'undefined'}]`);
                console.log(`   - 第一个轨迹类型:`, typeof tracks[0], tracks[0]);
            }

            overlayCtx.strokeStyle = '#00ff00';
            overlayCtx.lineWidth = 3; // 加粗线条，更容易看到
            overlayCtx.font = '16px Arial'; // 加大字体
            overlayCtx.fillStyle = '#00ff00';

            // 绘制所有有效的轨迹
            tracks.forEach((track, index) => {
                // 处理不同的bbox格式，有些可能是 [x, y, w, h] 格式
                let bbox = track.bbox;
                if (!bbox && track.xyxy) {
                    bbox = track.xyxy; // 尝试使用xyxy格式
                }
                
                if (bbox && Array.isArray(bbox) && bbox.length === 4) {
                    let [x1, y1, x2, y2] = bbox;
                    
                    // 检查是否是xywh格式（第三、四个值相对较小）
                    if (x2 < x1 || y2 < y1) {
                        // 可能是xywh格式，转换为xyxy
                        [x1, y1, x2, y2] = [x1, y1, x1 + x2, y1 + y2];
                    }
                    
                    const w = x2 - x1;
                    const h = y2 - y1;
                    
                    // 验证bbox有效性
                    if (w <= 0 || h <= 0 || x1 < 0 || y1 < 0) {
                        console.warn(`⚠️ 无效bbox [${cameraId}][${index}]: [${track.bbox.join(', ')}] -> [${x1}, ${y1}, ${x2}, ${y2}]`);
                        return;
                    }
                    
                    // 使用从API获取的实际帧尺寸进行缩放
                    const scaleX = overlayCanvas.width / sourceWidth;
                    const scaleY = overlayCanvas.height / sourceHeight;
                    
                    const canvasX = x1 * scaleX;
                    const canvasY = y1 * scaleY;
                    const canvasW = w * scaleX;
                    const canvasH = h * scaleY;
                    
                    // 调试：打印缩放后的坐标
                    if (index === 0) {
                        console.log(`   - 缩放比例: ${scaleX.toFixed(2)}x, ${scaleY.toFixed(2)}y`);
                        console.log(`   - 原始bbox: [${x1}, ${y1}, ${x2}, ${y2}]`);
                        console.log(`   - Canvas坐标: [${canvasX.toFixed(1)}, ${canvasY.toFixed(1)}, ${canvasW.toFixed(1)}, ${canvasH.toFixed(1)}]`);
                    }
                    
                    // 绘制检测框
                    overlayCtx.strokeRect(canvasX, canvasY, canvasW, canvasH);
                    
                    // 绘制标签，带背景
                    const label = `ID: ${track.global_id || track.track_id} (${(track.confidence || 0).toFixed(2)})`;
                    const labelY = Math.max(canvasY - 5, 20); // 确保标签不超出画布顶部
                    
                    // 绘制文字背景
                    const textMetrics = overlayCtx.measureText(label);
                    overlayCtx.fillStyle = 'rgba(0, 255, 0, 0.8)';
                    overlayCtx.fillRect(canvasX - 2, labelY - 18, textMetrics.width + 4, 20);
                    
                    // 绘制文字
                    overlayCtx.fillStyle = '#000000';
                    overlayCtx.fillText(label, canvasX, labelY);
                } else {
                    console.warn(`⚠️ 缺少或无效bbox [${cameraId}][${index}]:`, track);
                }
            });
        });
    }
    
    updateHotspots(hotspots) {
        const container = document.getElementById('hotspots-list');
        container.innerHTML = '';
        
        hotspots.forEach(hotspot => {
            const item = document.createElement('div');
            item.className = 'hotspot-item';
            item.innerHTML = `
                <strong>位置:</strong> (${hotspot.x.toFixed(1)}, ${hotspot.y.toFixed(1)})<br>
                <strong>密度:</strong> ${hotspot.density.toFixed(2)}
            `;
            container.appendChild(item);
        });
    }
    
    updateResidenceEvents(events) {
        const container = document.getElementById('residence-events');
        container.innerHTML = '';
        
        events.forEach(event => {
            const item = document.createElement('div');
            item.className = 'residence-event';
            item.innerHTML = `
                <strong>ID:</strong> ${event.global_id}<br>
                <strong>区域:</strong> ${event.area}<br>
                <strong>时长:</strong> ${event.duration.toFixed(1)}s
            `;
            container.appendChild(item);
        });
    }
    
    initCharts() {
        try {
            // 检查Chart.js是否可用
            if (typeof Chart === 'undefined') {
                console.error('❌ Chart.js 未加载');
                return;
            }
            
            // 初始化人流量图表
            const flowCanvas = document.getElementById('flow-chart');
            if (!flowCanvas) {
                console.error('❌ 找不到流量图表画布');
                return;
            }
            
            const flowCtx = flowCanvas.getContext('2d');
            this.charts.flow = new Chart(flowCtx, {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [{
                        label: '人流量',
                        data: [],
                        borderColor: '#3498db',
                        backgroundColor: 'rgba(52, 152, 219, 0.1)',
                        tension: 0.4
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            beginAtZero: true
                        }
                    },
                    plugins: {
                        legend: {
                            display: true
                        }
                    }
                }
            });
            console.log('✅ 人流量图表初始化成功');
        } catch (error) {
            console.error('❌ 图表初始化失败:', error);
        }
    }
    
    updateFlowChart(metrics) {
        try {
            const chart = this.charts.flow;
            if (!chart) {
                console.warn('⚠️ 人流量图表未初始化');
                return;
            }
            
            const now = new Date().toLocaleTimeString();
            
            chart.data.labels.push(now);
            chart.data.datasets[0].data.push(metrics.total_people || 0);
            
            // 限制数据点数量
            if (chart.data.labels.length > 20) {
                chart.data.labels.shift();
                chart.data.datasets[0].data.shift();
            }
            
            chart.update('none');
        } catch (error) {
            console.error('❌ 更新流量图表失败:', error);
        }
    }
    
    updateConnectionStatus(connected) {
        const statusDot = document.getElementById('connection-status');
        statusDot.className = connected ? 'status-dot connected' : 'status-dot';
    }
    
    bindEvents() {
        // 清除轨迹按钮
        document.getElementById('clear-trajectories').addEventListener('click', () => {
            this.trajectories = {};
            this.personTracks = {};
            console.log('🧹 轨迹已清除');
        });
        
        // 热力图切换
        document.getElementById('toggle-heatmap').addEventListener('click', () => {
            this.showHeatmap = !this.showHeatmap;
            console.log('🌡️ 热力图:', this.showHeatmap ? '开启' : '关闭');
        });
        
        // 轨迹长度调整
        document.getElementById('trajectory-length').addEventListener('input', (e) => {
            this.maxTrajectoryLength = parseInt(e.target.value);
            console.log('📏 轨迹长度:', this.maxTrajectoryLength);
        });
    }
    
    startRenderLoop() {
        const render = () => {
            this.updateAndRenderMap();
            this.drawVideoOverlays();
            this.updateSystemStats();
            requestAnimationFrame(render);
        };
        render();
    }
    
    startVideoLoop() {
        let activeRequests = 0;
        const cameraIds = Object.keys(this.cameras);
        let currentCameraIndex = 0;
        
        const updateVideos = async () => {
            if (activeRequests < this.maxConcurrentRequests && cameraIds.length > 0) {
                // 轮流更新摄像头，避免同时请求所有摄像头
                const cameraId = cameraIds[currentCameraIndex];
                currentCameraIndex = (currentCameraIndex + 1) % cameraIds.length;
                
                activeRequests++;
                try {
                    await this.fetchCameraFrame(cameraId);
                } catch (error) {
                    // 错误已在fetchCameraFrame中处理
                } finally {
                    activeRequests--;
                }
            }
            // 使用更长的间隔来减少服务器负载
            setTimeout(updateVideos, this.frameUpdateInterval);
        };
        updateVideos();
    }
    
    async fetchCameraFrame(cameraId) {
        // 限制每个摄像头的更新频率
        const now = Date.now();
        const lastUpdate = this.lastFrameUpdate[cameraId] || 0;
        if (now - lastUpdate < this.frameUpdateInterval) {
            return; // 跳过太频繁的更新
        }
        this.lastFrameUpdate[cameraId] = now;
        
        try {
            // 使用兼容性更好的超时控制
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 3000); // 3秒超时
            
            const response = await fetch(`/api/cameras/${cameraId}/frame`, {
                signal: controller.signal
            });
            
            clearTimeout(timeoutId);
            if (!response.ok) return;

            const data = await response.json();
            
            if (data.frame) {
                this.updateVideoFrame(cameraId, data.frame);
            }
            
            const videoData = this.videoCanvases[cameraId];
            if (videoData) {
                // 添加时间戳验证和调试信息
                const currentTime = Date.now() / 1000; // 转换为秒
                const frameTime = data.timestamp || 0;
                const timeDiff = Math.abs(currentTime - frameTime);
                
                // 如果数据太旧（超过10秒），则清空轨迹
                if (timeDiff > 10) {
                    console.warn(`⚠️ 摄像头 ${cameraId} 数据过期: ${timeDiff.toFixed(1)}s ago`);
                    videoData.tracks = [];
                } else {
                    // 更新轨迹数据，包含bbox
                    videoData.tracks = data.tracks ? data.tracks.map(t => ({ ...t, camera_id: cameraId })) : [];
                    
                    // 调试信息：如果有检测框，记录数量和同步状态
                    if (data.tracks && data.tracks.length > 0) {
                        console.log(`📦 摄像头 ${cameraId}: ${data.tracks.length} 个检测框, 同步状态: ${data.sync_status}, 延迟: ${timeDiff.toFixed(1)}s`);
                        
                        // 输出第一个轨迹的详细信息用于调试
                        const firstTrack = data.tracks[0];
                        console.log(`   第一个轨迹详情:`, {
                            track_id: firstTrack.track_id,
                            global_id: firstTrack.global_id,
                            bbox: firstTrack.bbox,
                            confidence: firstTrack.confidence,
                            timestamp: firstTrack.timestamp
                        });
                    }
                }

                // 存储原始帧尺寸用于缩放
                if (data.width && data.height) {
                    videoData.sourceWidth = data.width;
                    videoData.sourceHeight = data.height;
                }
            }
        } catch (error) {
            if (error.name === 'AbortError') {
                console.warn(`⏰ 摄像头 ${cameraId} 请求超时`);
            } else {
                console.error(`❌ 获取摄像头 ${cameraId} 帧失败:`, error.message);
            }
        }
    }

    updateAndRenderMap() {
        if (!this.mapCtx || !this.floorLayout) return;

        const now = Date.now();
        const { width, height } = this.mapCanvas;
        const canvasWidth = width / 2;
        const canvasHeight = height / 2;

        this.mapCtx.clearRect(0, 0, canvasWidth, canvasHeight);
        this.drawFloorLayout(canvasWidth, canvasHeight);

        // 清理过期的轨迹
        this.cleanupInactiveTracks(now);

        // 平滑更新并添加历史轨迹点
        Object.entries(this.personTracks).forEach(([id, track]) => {
            // 如果轨迹在10秒内没有更新，则标记为不活跃
            if (now - track.lastUpdate > 10000) {
                track.active = false;
            }
            
            if (!track.active) return;

            // 线性插值 (lerp) 实现平滑移动
            track.x += (track.targetX - track.x) * 0.1;
            track.y += (track.targetY - track.y) * 0.1;

            if (!this.trajectories[id]) {
                this.trajectories[id] = { points: [], color: this.generateTrajectoryColor(id) };
            }
            const trajectory = this.trajectories[id];
            trajectory.points.push({ x: track.x, y: track.y });

            if (trajectory.points.length > this.maxTrajectoryLength) {
                trajectory.points.shift();
            }
        });

        this.drawTrajectories(canvasWidth, canvasHeight);
    }
    
    drawFloorLayout(canvasWidth, canvasHeight) {
        try {
            // 支持新的zones数据结构
            const zones = this.floorLayout.zones || this.floorLayout.areas;
            
            if (!this.floorLayout || !zones) {
                console.warn('⚠️ 楼层布局数据不完整');
                return;
            }
            
            const { width: layoutWidth, height: layoutHeight } = this.floorLayout;
            
            if (!layoutWidth || !layoutHeight || !zones) {
                console.warn('⚠️ 楼层布局参数无效');
                return;
            }
            
            // 计算缩放比例
            const scaleX = canvasWidth / layoutWidth;
            const scaleY = canvasHeight / layoutHeight;
            
            // 绘制区域
            Object.entries(zones).forEach(([zoneName, bounds]) => {
                try {
                    if (!bounds || !Array.isArray(bounds) || bounds.length < 2) {
                        console.warn(`⚠️ 区域 ${zoneName} 边界数据无效`);
                        return;
                    }
                    
                    const [[x1, y1], [x2, y2]] = bounds;
                    
                    if (typeof x1 !== 'number' || typeof y1 !== 'number' || 
                        typeof x2 !== 'number' || typeof y2 !== 'number') {
                        console.warn(`⚠️ 区域 ${zoneName} 坐标数据无效`);
                        return;
                    }
                    
                    // 转换坐标
                    const canvasX1 = x1 * scaleX;
                    const canvasY1 = y1 * scaleY;
                    const canvasX2 = x2 * scaleX;
                    const canvasY2 = y2 * scaleY;
                    
                    // 根据CITIC区域名称设置样式
                    if (zoneName.includes('hall')) {
                        this.mapCtx.fillStyle = 'rgba(52, 152, 219, 0.3)';  // 蓝色 - 大厅区域
                        this.mapCtx.strokeStyle = '#3498db';
                    } else if (zoneName.includes('corridor') || zoneName.includes('PF') || zoneName.includes('PC')) {
                        this.mapCtx.fillStyle = 'rgba(155, 89, 182, 0.3)';  // 紫色 - 走廊通道
                        this.mapCtx.strokeStyle = '#9b59b6';
                    } else if (zoneName.includes('showroom')) {
                        this.mapCtx.fillStyle = 'rgba(230, 126, 34, 0.3)';  // 橙色 - 展示厅
                        this.mapCtx.strokeStyle = '#e67e22';
                    } else if (zoneName.includes('escalator')) {
                        this.mapCtx.fillStyle = 'rgba(241, 196, 15, 0.3)';  // 黄色 - 电梯区
                        this.mapCtx.strokeStyle = '#f1c40f';
                    } else if (zoneName.includes('outside')) {
                        this.mapCtx.fillStyle = 'rgba(46, 204, 113, 0.3)';  // 绿色 - 室外区域
                        this.mapCtx.strokeStyle = '#2ecc71';
                    } else {
                        this.mapCtx.fillStyle = 'rgba(149, 165, 166, 0.3)';  // 灰色 - 其他区域
                        this.mapCtx.strokeStyle = '#95a5a6';
                    }
                    
                    // 绘制区域
                    this.mapCtx.fillRect(canvasX1, canvasY1, canvasX2 - canvasX1, canvasY2 - canvasY1);
                    this.mapCtx.strokeRect(canvasX1, canvasY1, canvasX2 - canvasX1, canvasY2 - canvasY1);
                    
                    // 绘制标签
                    this.mapCtx.fillStyle = '#2c3e50';
                    this.mapCtx.font = '12px Arial';
                    this.mapCtx.fillText(zoneName, canvasX1 + 5, canvasY1 + 15);
                    
                } catch (areaError) {
                    console.error(`❌ 绘制区域 ${zoneName} 失败:`, areaError);
                }
            });
        } catch (error) {
            console.error('❌ 绘制楼层布局失败:', error);
        }
    }
    
    drawTrajectories(canvasWidth, canvasHeight) {
        const { width: layoutWidth, height: layoutHeight } = this.floorLayout;
        const scaleX = canvasWidth / layoutWidth;
        const scaleY = canvasHeight / layoutHeight;
        
        // 绘制历史轨迹线
        Object.values(this.trajectories).forEach(trajectory => {
            if (trajectory.points.length < 2) return;
            this.mapCtx.strokeStyle = trajectory.color;
            this.mapCtx.lineWidth = 1.5;
            this.mapCtx.globalAlpha = 0.7;
            this.mapCtx.beginPath();
            trajectory.points.forEach((point, index) => {
                const canvasX = point.x * scaleX;
                const canvasY = point.y * scaleY;
                if (index === 0) this.mapCtx.moveTo(canvasX, canvasY);
                else this.mapCtx.lineTo(canvasX, canvasY);
            });
            this.mapCtx.stroke();
            this.mapCtx.globalAlpha = 1.0;
        });

        // 绘制当前人员位置
        Object.entries(this.personTracks).forEach(([id, track]) => {
            if (!track.active) return;
            
            const canvasX = track.x * scaleX;
            const canvasY = track.y * scaleY;
            const color = this.trajectories[id]?.color || '#e74c3c';

            // 绘制代表人的圆点
            this.mapCtx.fillStyle = color;
            this.mapCtx.beginPath();
            this.mapCtx.arc(canvasX, canvasY, 5, 0, 2 * Math.PI);
            this.mapCtx.fill();
            
            // 绘制ID
            this.mapCtx.fillStyle = '#2c3e50';
            this.mapCtx.font = '12px Arial';
            this.mapCtx.fillText(id, canvasX + 8, canvasY - 8);
        });
    }
    
    generateTrajectoryColor(globalId) {
        const colors = ['#ff4444', '#44ff44', '#4444ff', '#ffff44', '#ff44ff', '#44ffff'];
        return colors[globalId % colors.length];
    }
    
    cleanupInactiveTracks(now) {
        // 清理不活跃的轨迹
        const trackIds = Object.keys(this.personTracks);
        let removedCount = 0;
        
        trackIds.forEach(id => {
            const track = this.personTracks[id];
            if (now - track.lastUpdate > this.inactiveTrackTimeout) {
                delete this.personTracks[id];
                delete this.trajectories[id];
                removedCount++;
            }
        });
        
        if (removedCount > 0) {
            console.log(`🧹 清理了 ${removedCount} 个不活跃轨迹`);
        }
        
        // 如果轨迹数量超过限制，删除最旧的
        const activeTrackIds = Object.keys(this.personTracks);
        if (activeTrackIds.length > this.maxTotalTracks) {
            // 按最后更新时间排序
            const sortedIds = activeTrackIds.sort((a, b) => 
                this.personTracks[a].lastUpdate - this.personTracks[b].lastUpdate
            );
            
            // 删除最旧的轨迹
            const toRemove = sortedIds.slice(0, sortedIds.length - this.maxTotalTracks);
            toRemove.forEach(id => {
                delete this.personTracks[id];
                delete this.trajectories[id];
            });
            
            console.log(`🧹 轨迹数量超限，清理了 ${toRemove.length} 个最旧轨迹`);
        }
    }
    
    performMemoryCleanup() {
        console.log('🧹 执行内存清理...');
        
        // 清理不活跃的轨迹
        const now = Date.now();
        this.cleanupInactiveTracks(now);
        
        // 清理过期的视频帧缓存
        Object.keys(this.latest_frames || {}).forEach(cameraId => {
            const frameData = this.latest_frames[cameraId];
            if (frameData && now - frameData.timestamp * 1000 > 30000) {
                delete this.latest_frames[cameraId];
            }
        });
        
        // 强制垃圾回收提示（浏览器可能会忽略）
        if (window.gc) {
            window.gc();
        }
        
        // 记录当前内存使用情况
        if (performance.memory) {
            const memInfo = performance.memory;
            console.log(`📊 内存使用: ${(memInfo.usedJSHeapSize / 1048576).toFixed(2)}MB / ${(memInfo.totalJSHeapSize / 1048576).toFixed(2)}MB`);
        }
    }
    
    startWebSocketHeartbeat() {
        // 清理旧的心跳定时器
        if (this.heartbeatInterval) {
            clearInterval(this.heartbeatInterval);
        }
        
        // 每20秒发送一次心跳，并加入心跳检测
        this.heartbeatInterval = setInterval(() => {
            if (this.websocket && this.websocket.readyState === WebSocket.OPEN) {
                try {
                    this.websocket.send(JSON.stringify({ type: 'ping', timestamp: Date.now() }));
                    console.log('💓 发送WebSocket心跳');
                    
                    // 设置心跳超时检测
                    if (this.pongTimeout) {
                        clearTimeout(this.pongTimeout);
                    }
                    this.pongTimeout = setTimeout(() => {
                        console.warn('⚠️ WebSocket心跳超时，关闭连接');
                        this.websocket.close();
                    }, 10000); // 10秒内没有pong响应就关闭连接
                    
                } catch (error) {
                    console.error('❌ WebSocket心跳发送失败:', error);
                    this.websocket.close();
                }
            }
        }, 20000); // 20秒
    }
    
    async updateSystemStats() {
        const now = Date.now();
        // 限制更新频率
        if (now - this.lastStatsUpdate < this.statsUpdateInterval) {
            return;
        }
        this.lastStatsUpdate = now;
        
        try {
            // 使用兼容性更好的超时控制
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 2000); // 2秒超时
            
            const response = await fetch('/api/stats', {
                signal: controller.signal
            });
            
            clearTimeout(timeoutId);
            if (!response.ok) {
                // 如果API不可用，显示静态信息
                const statsContainer = document.getElementById('system-stats');
                if (statsContainer) {
                    statsContainer.innerHTML = `
                        <div class="stat-item">
                            <span>状态:</span>
                            <span class="stat-value">API未连接</span>
                        </div>
                    `;
                }
                return;
            }
            const stats = await response.json();
            console.log('📊 系统统计:', stats);
            
            const statsContainer = document.getElementById('system-stats');
            statsContainer.innerHTML = `
                <div class="stat-item">
                    <span>消息总数:</span>
                    <span class="stat-value">${stats.total_messages_received || 0}</span>
                </div>
                <div class="stat-item">
                    <span>WebSocket连接:</span>
                    <span class="stat-value">${stats.active_websockets || 0}</span>
                </div>
                <div class="stat-item">
                    <span>数据库状态:</span>
                    <span class="stat-value">${stats.has_db_connection ? '正常' : '异常'}</span>
                </div>
                <div class="stat-item">
                    <span>轨迹数量:</span>
                    <span class="stat-value">${Object.keys(this.trajectories).length}</span>
                </div>
            `;
        } catch (error) {
            console.error('❌ 更新系统统计失败:', error);
        }
    }
}

// 启动应用
document.addEventListener('DOMContentLoaded', () => {
    window.mallFlowApp = new MallFlowApp();
});