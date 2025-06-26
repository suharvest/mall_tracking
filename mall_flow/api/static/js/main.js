// Mall Flow 前端JavaScript

class MallFlowApp {
    constructor() {
        this.websocket = null;
        this.cameras = {};
        
        // 轨迹和跟踪对象管理
        this.trajectories = {}; // { global_id: { points: [], color: '...' } }
        this.personTracks = {}; // { global_id: { x, y, targetX, targetY, lastUpdate: timestamp } }
        this.latest_frames = {}; // { camera_id: { timestamp, frame, width, height } }
        
        this.maxTrajectoryLength = 100;  // 增加轨迹历史点数量
        this.maxTotalTracks = 100;  // 限制同时跟踪的最大人数
        this.inactiveTrackTimeout = 10000; // 10秒后清理不活跃轨迹
        this.trajectoryRetentionTime = 5000; // 轨迹保留5秒，即使API中暂时没有
        this.showHeatmap = false;
        this.charts = {};
        this.lastStatsUpdate = 0;  // 限制统计更新频率
        this.statsUpdateInterval = 10000; // 10秒更新一次，降低服务器负载 // 5秒更新一次统计
        this.frameUpdateInterval = 100; // 100ms更新一次视频帧 (10 FPS) - 提高频率
        this.trajectoryUpdateInterval = 1000; // 1秒更新一次轨迹数据
        this.lastFrameUpdate = {}; // 记录每个摄像头的最后更新时间
        this.maxConcurrentRequests = 1; // 限制并发请求数
        
        // Canvas相关
        this.mapCanvas = null;
        this.mapCtx = null;
        this.cameraOverlayCanvas = null;
        this.cameraOverlayCtx = null;
        this.videoCanvases = {}; // { cameraId: { videoCanvas, videoCtx, overlayCanvas, overlayCtx, tracks: [] } }
        
        // 布局信息
        this.floorLayout = null;
        this.floorMapImage = null;
        
        // 地图显示选项
        this.showCameraViews = true;  // 默认显示摄像头视野
        this.showZoneAnnotations = true;
        this.showTrajectoryLines = true;
        this.showOverlapRegions = true;
        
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
        
        // 启动检测数据轮询 (代替WebSocket)
        this.startDetectionPolling();
        
        // 轨迹数据现在通过WebSocket获取，清理旧数据
        this.startTrajectoryPolling();
        
        // 移除测试代码
        // setTimeout(() => {
        //     this.testBBoxDrawing();
        // }, 5000);
    }
    
    initDOMElements() {
        // 地图画布
        this.mapCanvas = document.getElementById('trajectory-map');
        this.mapCtx = this.mapCanvas.getContext('2d');
        
        // 摄像头覆盖层画布
        this.cameraOverlayCanvas = document.getElementById('camera-overlay');
        this.cameraOverlayCtx = this.cameraOverlayCanvas.getContext('2d');
        
        // 地图背景图像
        this.floorMapImage = document.getElementById('floor-map-image');
        
        // 设置canvas分辨率（与图像尺寸匹配）
        const imageWidth = 765;
        const imageHeight = 405;
        
        this.mapCanvas.width = imageWidth;
        this.mapCanvas.height = imageHeight;
        this.cameraOverlayCanvas.width = imageWidth;
        this.cameraOverlayCanvas.height = imageHeight;
        
        console.log('✅ 地图画布初始化完成:', { width: imageWidth, height: imageHeight });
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
        // Log all incoming messages for debugging
        console.log(`[WebSocket] Received message of type: ${message.type}`);

        switch (message.type) {
            case 'analytics_update':
                this.updateAnalyticsData(message.data);
                break;
            case 'trajectory_update':
                this.updateTrajectories(message.data);
                break;
            case 'local_tracks_update':
                this.updateLocalTracks(message.data);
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
    
    updateTrajectories(data) {
        console.log('🗺️ 收到轨迹更新:', data);
        
        if (!data.global_tracks) {
            return;
        }
        
        const now = Date.now();
        
        // 更新每个全局轨迹
        data.global_tracks.forEach(track => {
            const globalId = track.global_id.toString();
            const worldPos = track.world_position;
            
            // 验证坐标有效性
            if (!worldPos || typeof worldPos.x !== 'number' || typeof worldPos.y !== 'number') {
                console.warn(`轨迹 ${globalId} 的坐标无效:`, worldPos);
                return;
            }
            
            // 转换世界坐标到画布坐标（基于30.6m x 16.2m的实际楼层尺寸）
            const canvasX = (worldPos.x / 30.6) * 765;  // 765px宽度
            const canvasY = (worldPos.y / 16.2) * 405;  // 405px高度
            
            console.log(`轨迹 ${globalId}: 世界坐标(${worldPos.x.toFixed(2)}, ${worldPos.y.toFixed(2)}) -> 画布坐标(${canvasX.toFixed(0)}, ${canvasY.toFixed(0)})`);
            
            // 更新或创建轨迹
            if (!this.trajectories[globalId]) {
                this.trajectories[globalId] = {
                    points: [],
                    color: this.getTrajectoryColor(parseInt(globalId)),
                    active: true
                };
            }
            
            // 添加新点到轨迹历史
            this.trajectories[globalId].points.push({ x: canvasX, y: canvasY });
            
            // 限制轨迹长度
            if (this.trajectories[globalId].points.length > this.maxTrajectoryLength) {
                this.trajectories[globalId].points.shift();
            }
            
            // 更新当前位置
            if (!this.personTracks[globalId]) {
                this.personTracks[globalId] = {
                    x: canvasX,
                    y: canvasY,
                    targetX: canvasX,
                    targetY: canvasY,
                    lastUpdate: now,
                    active: true,
                    confidence: track.confidence
                };
            } else {
                this.personTracks[globalId].targetX = canvasX;
                this.personTracks[globalId].targetY = canvasY;
                this.personTracks[globalId].lastUpdate = now;
                this.personTracks[globalId].confidence = track.confidence;
            }
        });
        
        // 清理过期轨迹
        if (data.removed_tracks) {
            data.removed_tracks.forEach(trackId => {
                const id = trackId.toString();
                delete this.trajectories[id];
                delete this.personTracks[id];
                console.log(`删除轨迹 ${id}`);
            });
        }
    }
    
    updateWorldTrajectories(data) {
        console.log('🗺️ 收到轨迹更新数据:', data);
        
        if (!data.trajectories) {
            console.log('⚠️ 轨迹数据中没有trajectories字段');
            return;
        }

        // 缓冲式轨迹清理：给轨迹一些时间在API中重新出现
        const apiTrajectoryIds = new Set(Object.keys(data.trajectories));
        const now = Date.now();
        
        Object.keys(this.trajectories).forEach(globalId => {
            if (!apiTrajectoryIds.has(globalId)) {
                // 如果轨迹不在API中，标记消失时间，但不立即删除
                if (!this.personTracks[globalId]) {
                    this.personTracks[globalId] = { lastUpdate: now, disappearTime: now };
                } else if (!this.personTracks[globalId].disappearTime) {
                    this.personTracks[globalId].disappearTime = now;
                }
                
                // 只有超过保留时间才删除
                if (now - this.personTracks[globalId].disappearTime > this.trajectoryRetentionTime) {
                    console.log(`🗑️ 轨迹 ${globalId} 超过保留时间(${this.trajectoryRetentionTime}ms)，删除`);
                    delete this.trajectories[globalId];
                    delete this.personTracks[globalId];
                }
            } else {
                // 轨迹重新出现，清除消失时间标记
                if (this.personTracks[globalId] && this.personTracks[globalId].disappearTime) {
                    console.log(`✅ 轨迹 ${globalId} 重新出现，清除消失标记`);
                    delete this.personTracks[globalId].disappearTime;
                }
            }
        });
        
        // 处理每个轨迹
        Object.keys(data.trajectories).forEach(globalId => {
            const trajectory = data.trajectories[globalId];
            console.log(`📍 处理轨迹 ${globalId}:`, trajectory);
            
            if (!trajectory.points || trajectory.points.length === 0) {
                console.log(`⚠️ 轨迹 ${globalId} 没有有效点数据`);
                return;
            }
            
            // 更新或创建轨迹对象
            if (!this.trajectories[globalId]) {
                this.trajectories[globalId] = {
                    points: [],
                    color: trajectory.color || this.getTrajectoryColor(globalId),
                    active: true
                };
                console.log(`🆕 创建新轨迹 ${globalId}，颜色: ${this.trajectories[globalId].color}`);
            }
            
            // 更新轨迹点（保留历史轨迹）
            this.trajectories[globalId].points = trajectory.points.slice(-this.maxTrajectoryLength);
            this.trajectories[globalId].active = trajectory.active !== false;
            this.trajectories[globalId].lastUpdate = now;
            
            // 如果有轨迹点，更新当前位置用于实时显示
            if (trajectory.points.length > 0) {
                const latestPoint = trajectory.points[trajectory.points.length - 1];
                if (!this.personTracks[globalId]) {
                    this.personTracks[globalId] = {
                        x: latestPoint.x,
                        y: latestPoint.y,
                        targetX: latestPoint.x,
                        targetY: latestPoint.y,
                        lastUpdate: now,
                        active: true
                    };
                } else {
                    // 更新目标位置以供平滑动画使用
                    this.personTracks[globalId].targetX = latestPoint.x;
                    this.personTracks[globalId].targetY = latestPoint.y;
                    this.personTracks[globalId].lastUpdate = now;
                    this.personTracks[globalId].active = true;
                }
                console.log(`📍 更新轨迹 ${globalId} 位置: (${latestPoint.x.toFixed(1)}, ${latestPoint.y.toFixed(1)})`);
            }
        });
        
        console.log(`✅ 轨迹更新完成，当前活跃轨迹数: ${Object.keys(this.trajectories).length}`);
    }
    
    getTrajectoryColor(globalId) {
        const colors = [
            "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
            "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9"
        ];
        return colors[parseInt(globalId) % colors.length];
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
        // Log to confirm this function is being called
        console.log('[drawVideoOverlays] Drawing overlays...');
        
        // 统计摄像头数据
        let camerasWithTracks = 0;
        let totalTracks = 0;

        Object.entries(this.videoCanvases).forEach(([cameraId, canvasData]) => {
            const { overlayCtx, overlayCanvas, tracks, sourceWidth, sourceHeight } = canvasData;
            
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
            
            // 统计数据
            if (tracks && tracks.length > 0) {
                camerasWithTracks++;
                totalTracks += tracks.length;
            }

            if (!tracks || tracks.length === 0 || !sourceWidth || !sourceHeight) {
                if (cameraId === 'PC') {
                    console.log(`[drawVideoOverlays] ${cameraId} 跳过绘制:`, {
                        tracks: tracks ? tracks.length : 'null',
                        sourceWidth,
                        sourceHeight
                    });
                }
                return;
            }

            // Log data for the first camera with tracks for debugging
            if (cameraId === 'PC' && tracks.length > 0) {
                 console.log(`[drawVideoOverlays] Drawing for ${cameraId}:`, { tracks, sourceWidth, sourceHeight });
            }

            const scaleX = overlayCanvas.width / sourceWidth;
            const scaleY = overlayCanvas.height / sourceHeight;

            tracks.forEach((track, index) => {
                const { bbox, local_track_id, global_id } = track;
                if (!bbox) return;

                const [x1, y1, x2, y2] = bbox;

                // Scale bounding box
                const scaledX = x1 * scaleX;
                const scaledY = y1 * scaleY;
                const scaledWidth = (x2 - x1) * scaleX;
                const scaledHeight = (y2 - y1) * scaleY;

                // 调试：输出绘制信息 (更详细)
                if (cameraId === 'PC' && index === 0) {
                    console.log(`[绘制] ${cameraId} 轨迹${index}: local_id=${local_track_id}, global_id=${global_id}`);
                    console.log(`[绘制] bbox原始=[${bbox.join(', ')}]`);
                    console.log(`[绘制] 缩放后=x:${scaledX.toFixed(1)}, y:${scaledY.toFixed(1)}, w:${scaledWidth.toFixed(1)}, h:${scaledHeight.toFixed(1)}`);
                    console.log(`[绘制] scaleX=${scaleX.toFixed(3)}, scaleY=${scaleY.toFixed(3)}`);
                }
                
                // Draw bounding box
                // 优先使用后端提供的颜色，保持一致性
                const color = track.color || this.getTrajectoryColor(global_id || local_track_id);
                overlayCtx.strokeStyle = color;
                overlayCtx.lineWidth = 2;
                overlayCtx.strokeRect(scaledX, scaledY, scaledWidth, scaledHeight);
                
                // Draw ID text
                overlayCtx.fillStyle = color;
                overlayCtx.font = '14px Arial';
                const id_text = global_id ? `G:${global_id}` : `L:${local_track_id}`;
                overlayCtx.fillText(id_text, scaledX, scaledY - 5);
            });
        });
        
        // 输出统计信息
        if (totalTracks > 0) {
            console.log(`[drawVideoOverlays] 绘制完成: ${camerasWithTracks} 个摄像头, ${totalTracks} 个轨迹`);
        }
    }
    
    updateHotspots(hotspots) {
        // 更新热力图数据
        this.latestHotspots = hotspots;
        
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
        
        // 摄像头视野切换
        document.getElementById('toggle-cameras').addEventListener('click', () => {
            this.showCameraViews = !this.showCameraViews;
            console.log('📹 摄像头视野:', this.showCameraViews ? '开启' : '关闭');
            // 立即重新绘制地图
            this.drawMap();
        });
        
        // 区域标注切换
        document.getElementById('toggle-zones').addEventListener('click', () => {
            this.showZoneAnnotations = !this.showZoneAnnotations;
            console.log('🏗️ 区域标注:', this.showZoneAnnotations ? '开启' : '关闭');
        });
        
        // 重叠区域切换
        document.getElementById('toggle-overlaps').addEventListener('click', () => {
            this.showOverlapRegions = !this.showOverlapRegions;
            console.log('🔄 重叠区域:', this.showOverlapRegions ? '开启' : '关闭');
        });
        
        // 轨迹线显示切换
        document.getElementById('show-trajectories').addEventListener('change', (e) => {
            this.showTrajectoryLines = e.target.checked;
            console.log('📈 轨迹线显示:', this.showTrajectoryLines ? '开启' : '关闭');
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

        // 开始视频循环
        updateVideos();
    }
    
    async fetchCameraFrame(cameraId) {
        try {
            const response = await fetch(`/api/cameras/${cameraId}/frame`);

            if (!response.ok) {
                // 如果获取失败，显示黑色方块
                const canvasData = this.videoCanvases[cameraId];
                if (canvasData) {
                    canvasData.videoCtx.fillStyle = 'black';
                    canvasData.videoCtx.fillRect(0, 0, canvasData.videoCanvas.width, canvasData.videoCanvas.height);
                }
                console.error(`❌ 获取摄像头 ${cameraId} 帧失败: ${response.status}`);
                return;
            }

            // --- 关键修复：处理原始图像数据 ---
            const blob = await response.blob();
            const imageUrl = URL.createObjectURL(blob);

            const img = new Image();
            img.onload = () => {
                const canvasData = this.videoCanvases[cameraId];
                if (canvasData) {
                    const { videoCanvas, videoCtx } = canvasData;
                    videoCtx.drawImage(img, 0, 0, videoCanvas.width, videoCanvas.height);
                }
                // 释放内存
                URL.revokeObjectURL(imageUrl);
            };
            img.onerror = () => {
                console.error(`❌ 渲染摄像头 ${cameraId} 帧失败`);
                URL.revokeObjectURL(imageUrl);
            };
            img.src = imageUrl;

        } catch (error) {
            console.error(`❌ 获取摄像头 ${cameraId} 帧时发生网络错误:`, error);
        }
    }

    updateAndRenderMap() {
        if (!this.mapCtx || !this.floorLayout) {
            console.log('⚠️ 地图渲染跳过：', { 
                mapCtx: !!this.mapCtx, 
                floorLayout: !!this.floorLayout 
            });
            return;
        }

        const now = Date.now();
        const canvasWidth = this.mapCanvas.width;
        const canvasHeight = this.mapCanvas.height;

        // 清除画布
        this.mapCtx.clearRect(0, 0, canvasWidth, canvasHeight);
        this.cameraOverlayCtx.clearRect(0, 0, canvasWidth, canvasHeight);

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

            // 只为现有轨迹添加平滑动画点，不创建新轨迹
            if (this.trajectories[id]) {
                const trajectory = this.trajectories[id];
                // 只有当轨迹存在时，才添加平滑动画点
                trajectory.points.push({ x: track.x, y: track.y });

                if (trajectory.points.length > this.maxTrajectoryLength) {
                    trajectory.points.shift();
                }
            }
        });

        // 绘制各个层级
        this.drawZoneAnnotations();
        this.drawCameraViews();
        this.drawOverlapRegions();
        this.drawTrajectories();
        this.drawCurrentPositions();
    }
    
    drawZoneAnnotations() {
        if (!this.showZoneAnnotations || !this.floorLayout || !this.floorLayout.dimensions) return;
        
        try {
            const zones = this.floorLayout.zones;
            if (!zones) return;
            
            const { width: layoutWidth, height: layoutHeight } = this.floorLayout.dimensions;
            const { width: imageWidth, height: imageHeight } = this.floorLayout.map_image;
            
            // 计算从世界坐标到画布坐标的缩放比例
            const scaleX = imageWidth / layoutWidth;
            const scaleY = imageHeight / layoutHeight;
            
            // 在轨迹画布上绘制区域标注
            Object.entries(zones).forEach(([zoneName, zoneData]) => {
                try {
                    const bounds = zoneData.rect;
                    if (!bounds || !Array.isArray(bounds) || bounds.length < 2) {
                        return;
                    }
                    
                    const [[x1, y1], [x2, y2]] = bounds;
                    
                    // 转换坐标到画布坐标
                    const canvasX1 = x1 * scaleX;
                    const canvasY1 = y1 * scaleY;
                    const canvasX2 = x2 * scaleX;
                    const canvasY2 = y2 * scaleY;
                    
                    // 根据区域类型设置样式
                    const type = zoneData.type;
                    let fillColor, strokeColor;
                    
                    switch (type) {
                        case 'hall':
                            fillColor = 'rgba(52, 152, 219, 0.2)';
                            strokeColor = '#3498db';
                            break;
                        case 'corridor':
                            fillColor = 'rgba(155, 89, 182, 0.2)';
                            strokeColor = '#9b59b6';
                            break;
                        case 'room':
                            fillColor = 'rgba(230, 126, 34, 0.2)';
                            strokeColor = '#e67e22';
                            break;
                        case 'escalator':
                            fillColor = 'rgba(241, 196, 15, 0.2)';
                            strokeColor = '#f1c40f';
                            break;
                        case 'outside':
                            fillColor = 'rgba(46, 204, 113, 0.2)';
                            strokeColor = '#2ecc71';
                            break;
                        default:
                            fillColor = 'rgba(149, 165, 166, 0.2)';
                            strokeColor = '#95a5a6';
                    }
                    
                    // 绘制区域
                    this.mapCtx.fillStyle = fillColor;
                    this.mapCtx.strokeStyle = strokeColor;
                    this.mapCtx.lineWidth = 2;
                    
                    this.mapCtx.fillRect(canvasX1, canvasY1, canvasX2 - canvasX1, canvasY2 - canvasY1);
                    this.mapCtx.strokeRect(canvasX1, canvasY1, canvasX2 - canvasX1, canvasY2 - canvasY1);
                    
                    // 绘制区域名称
                    this.mapCtx.fillStyle = '#2c3e50';
                    this.mapCtx.font = 'bold 12px Arial';
                    this.mapCtx.fillText(zoneData.name || zoneName, canvasX1 + 5, canvasY1 + 18);
                    
                } catch (areaError) {
                    console.error(`❌ 绘制区域 ${zoneName} 失败:`, areaError);
                }
            });
        } catch (error) {
            console.error('❌ 绘制区域标注失败:', error);
        }
    }
    
    drawCameraViews() {
        console.log('🎥 drawCameraViews called:', {
            showCameraViews: this.showCameraViews,
            hasCameras: !!this.cameras,
            hasFloorLayout: !!this.floorLayout,
            hasFloorDimensions: !!(this.floorLayout && this.floorLayout.dimensions),
            cameraCount: this.cameras ? Object.keys(this.cameras).length : 0
        });
        
        if (!this.showCameraViews || !this.cameras || !this.floorLayout || !this.floorLayout.dimensions) {
            console.log('⚠️ drawCameraViews 提前返回');
            return;
        }
        
        const { width: layoutWidth, height: layoutHeight } = this.floorLayout.dimensions;
        const { width: imageWidth, height: imageHeight } = this.floorLayout.map_image;
        
        // 计算从世界坐标到画布坐标的缩放比例
        const scaleX = imageWidth / layoutWidth;
        const scaleY = imageHeight / layoutHeight;
        
        // 在摄像头覆盖层画布上绘制
        Object.entries(this.cameras).forEach(([cameraId, config]) => {
            try {
                const polygon = config.visibility_polygon;
                if (!polygon || !Array.isArray(polygon) || polygon.length < 3) {
                    console.warn(`⚠️ 摄像头 ${cameraId} 没有有效的可见区域多边形`);
                    return;
                }
                
                // 设置摄像头特定的颜色
                const cameraColors = {
                    'HallWide': 'rgba(52, 152, 219, 0.3)',
                    'HallSeg': 'rgba(155, 89, 182, 0.3)',
                    'PC': 'rgba(230, 126, 34, 0.3)',
                    'PF': 'rgba(241, 196, 15, 0.3)',
                    'Showroom': 'rgba(231, 76, 60, 0.3)'
                };
                
                const fillColor = cameraColors[cameraId] || 'rgba(149, 165, 166, 0.3)';
                const strokeColor = fillColor.replace('0.3', '0.8');
                
                this.cameraOverlayCtx.fillStyle = fillColor;
                this.cameraOverlayCtx.strokeStyle = strokeColor;
                this.cameraOverlayCtx.lineWidth = 2;
                
                // 绘制多边形
                this.cameraOverlayCtx.beginPath();
                polygon.forEach((point, index) => {
                    const [x, y] = point;
                    const canvasX = x * scaleX;
                    const canvasY = y * scaleY;
                    
                    if (index === 0) {
                        this.cameraOverlayCtx.moveTo(canvasX, canvasY);
                    } else {
                        this.cameraOverlayCtx.lineTo(canvasX, canvasY);
                    }
                });
                this.cameraOverlayCtx.closePath();
                this.cameraOverlayCtx.fill();
                this.cameraOverlayCtx.stroke();
                
                // 绘制摄像头位置点
                const position = config.position;
                if (position && position.length >= 2) {
                    const [camX, camY] = position;
                    const canvasCamX = camX * scaleX;
                    const canvasCamY = camY * scaleY;
                    
                    // 绘制摄像头图标
                    this.cameraOverlayCtx.fillStyle = '#2c3e50';
                    this.cameraOverlayCtx.beginPath();
                    this.cameraOverlayCtx.arc(canvasCamX, canvasCamY, 4, 0, 2 * Math.PI);
                    this.cameraOverlayCtx.fill();
                    
                    // 绘制摄像头标签
                    this.cameraOverlayCtx.font = 'bold 10px Arial';
                    this.cameraOverlayCtx.fillStyle = '#2c3e50';
                    this.cameraOverlayCtx.fillText(cameraId, canvasCamX + 6, canvasCamY - 6);
                }
                
            } catch (error) {
                console.error(`❌ 绘制摄像头 ${cameraId} 视野失败:`, error);
            }
        });
    }
    
    drawOverlapRegions() {
        if (!this.showOverlapRegions || !this.floorLayout || !this.floorLayout.dimensions) return;
        
        const overlapRegions = this.floorLayout.overlap_regions;
        if (!overlapRegions) return;
        
        const { width: layoutWidth, height: layoutHeight } = this.floorLayout.dimensions;
        const { width: imageWidth, height: imageHeight } = this.floorLayout.map_image;
        
        // 计算从世界坐标到画布坐标的缩放比例
        const scaleX = imageWidth / layoutWidth;
        const scaleY = imageHeight / layoutHeight;
        
        // 在轨迹画布上绘制重叠区域
        Object.entries(overlapRegions).forEach(([regionName, regionData]) => {
            try {
                const area = regionData.area;
                const cameras = regionData.cameras;
                
                if (!area || !Array.isArray(area) || area.length < 2) {
                    console.warn(`⚠️ 重叠区域 ${regionName} 没有有效的区域定义`);
                    return;
                }
                
                const [[x1, y1], [x2, y2]] = area;
                
                // 转换坐标到画布坐标
                const canvasX1 = x1 * scaleX;
                const canvasY1 = y1 * scaleY;
                const canvasX2 = x2 * scaleX;
                const canvasY2 = y2 * scaleY;
                
                // 重叠区域使用独特的颜色和样式
                this.mapCtx.fillStyle = 'rgba(255, 87, 34, 0.4)';  // 橙红色，更高透明度
                this.mapCtx.strokeStyle = '#FF5722';
                this.mapCtx.lineWidth = 3;
                this.mapCtx.setLineDash([5, 5]);  // 虚线样式
                
                // 绘制矩形区域
                this.mapCtx.fillRect(canvasX1, canvasY1, canvasX2 - canvasX1, canvasY2 - canvasY1);
                this.mapCtx.strokeRect(canvasX1, canvasY1, canvasX2 - canvasX1, canvasY2 - canvasY1);
                
                // 重置线型
                this.mapCtx.setLineDash([]);
                
                // 绘制重叠区域标签
                this.mapCtx.fillStyle = '#FFFFFF';
                this.mapCtx.font = 'bold 11px Arial';
                const labelText = `${regionName}`;
                const labelX = canvasX1 + 5;
                const labelY = canvasY1 + 15;
                
                // 绘制标签背景
                const textMetrics = this.mapCtx.measureText(labelText);
                this.mapCtx.fillStyle = 'rgba(255, 87, 34, 0.9)';
                this.mapCtx.fillRect(labelX - 3, labelY - 12, textMetrics.width + 6, 16);
                
                // 绘制标签文字
                this.mapCtx.fillStyle = '#FFFFFF';
                this.mapCtx.fillText(labelText, labelX, labelY);
                
                // 绘制相关摄像头信息
                if (cameras && cameras.length > 0) {
                    const cameraText = cameras.join(' + ');
                    this.mapCtx.font = '9px Arial';
                    this.mapCtx.fillStyle = '#FFFFFF';
                    this.mapCtx.fillText(cameraText, labelX, labelY + 14);
                }
                
            } catch (error) {
                console.error(`❌ 绘制重叠区域 ${regionName} 失败:`, error);
            }
        });
    }
    
    drawTrajectories() {
        if (!this.showTrajectoryLines) {
            console.log('🚫 轨迹线显示已禁用');
            return;
        }
        
        console.log(`🎨 开始绘制轨迹，当前轨迹数: ${Object.keys(this.trajectories).length}`);
        
        let drawnCount = 0;
        
        // 绘制历史轨迹线
        Object.entries(this.trajectories).forEach(([globalId, trajectory]) => {
            if (!trajectory.points || trajectory.points.length < 1) {
                console.log(`⚠️ 轨迹 ${globalId} 点数不足: ${trajectory.points ? trajectory.points.length : 0}`);
                return;
            }
            
            // 单点轨迹绘制为圆点
            if (trajectory.points.length === 1) {
                const point = trajectory.points[0];
                console.log(`🔴 绘制单点轨迹 ${globalId} 在: (${point.x.toFixed(1)}, ${point.y.toFixed(1)})`);
                
                this.mapCtx.fillStyle = trajectory.color || '#FF6B6B';
                this.mapCtx.globalAlpha = 0.8;
                this.mapCtx.beginPath();
                this.mapCtx.arc(point.x, point.y, 8, 0, 2 * Math.PI);
                this.mapCtx.fill();
                this.mapCtx.globalAlpha = 1.0;
                drawnCount++;
                return;
            }
            
            console.log(`🖊️ 绘制轨迹 ${globalId}，点数: ${trajectory.points.length}，颜色: ${trajectory.color}`);
            
            this.mapCtx.strokeStyle = trajectory.color || '#FF6B6B';
            this.mapCtx.lineWidth = 3;
            this.mapCtx.globalAlpha = 0.8;
            this.mapCtx.beginPath();
            
            trajectory.points.forEach((point, index) => {
                // API已经转换为像素坐标，直接使用
                const canvasX = point.x;
                const canvasY = point.y;
                
                if (index === 0) {
                    this.mapCtx.moveTo(canvasX, canvasY);
                    console.log(`📍 轨迹 ${globalId} 起点: (${canvasX.toFixed(1)}, ${canvasY.toFixed(1)})`);
                } else {
                    this.mapCtx.lineTo(canvasX, canvasY);
                }
            });
            
            this.mapCtx.stroke();
            this.mapCtx.globalAlpha = 1.0;
            drawnCount++;
        });
        
        console.log(`✅ 完成绘制 ${drawnCount} 条轨迹线`);
    }
    
    drawCurrentPositions() {
        console.log(`👥 开始绘制当前位置，活跃人员数: ${Object.keys(this.personTracks).length}`);
        
        let drawnCount = 0;
        
        // 绘制当前人员位置
        Object.entries(this.personTracks).forEach(([id, track]) => {
            if (!track.active) return;
            
            // API已经转换为像素坐标，直接使用
            const canvasX = track.x;
            const canvasY = track.y;
            const color = this.trajectories[id]?.color || '#e74c3c';

            console.log(`👤 绘制人员 ${id} 位置: (${canvasX.toFixed(1)}, ${canvasY.toFixed(1)})，颜色: ${color}`);

            // 绘制代表人的圆点（带白色边框）
            this.mapCtx.fillStyle = '#ffffff';
            this.mapCtx.beginPath();
            this.mapCtx.arc(canvasX, canvasY, 7, 0, 2 * Math.PI);
            this.mapCtx.fill();
            
            this.mapCtx.fillStyle = color;
            this.mapCtx.beginPath();
            this.mapCtx.arc(canvasX, canvasY, 5, 0, 2 * Math.PI);
            this.mapCtx.fill();
            
            // 绘制ID标签（带背景）
            this.mapCtx.font = 'bold 11px Arial';
            const text = `ID:${id}`;
            const textMetrics = this.mapCtx.measureText(text);
            const textX = canvasX + 10;
            const textY = canvasY - 10;
            
            // 绘制标签背景
            this.mapCtx.fillStyle = 'rgba(255, 255, 255, 0.9)';
            this.mapCtx.fillRect(textX - 2, textY - 12, textMetrics.width + 4, 14);
            
            // 绘制标签文字
            this.mapCtx.fillStyle = '#2c3e50';
            this.mapCtx.fillText(text, textX, textY);
            
            drawnCount++;
        });
        
        console.log(`✅ 完成绘制 ${drawnCount} 个当前位置`);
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
            
            // 更新顶部状态栏的总人数和活跃轨迹
            const totalPeople = stats.latest_global_tracks || Object.keys(this.trajectories).length;
            const activeTracks = Object.keys(this.trajectories).filter(id => this.trajectories[id].active !== false).length;
            
            document.getElementById('total-people').textContent = totalPeople;
            document.getElementById('active-tracks').textContent = activeTracks;
        } catch (error) {
            console.error('❌ 更新系统统计失败:', error);
        }
    }

    updateLocalTracks(data) {
        // Log the received track data for debugging
        console.log('[updateLocalTracks] Received data:', data);

        // 添加时间戳验证，忽略超过30秒的旧数据（更宽松）
        const currentTime = Date.now() / 1000;
        const dataTimestamp = data.timestamp;
        if (dataTimestamp && (currentTime - dataTimestamp) > 30.0) {
            console.log(`[updateLocalTracks] 忽略旧数据: 当前=${currentTime.toFixed(2)}, 数据=${dataTimestamp.toFixed(2)}, 差异=${(currentTime - dataTimestamp).toFixed(2)}s`);
            return;
        }

        const cameraId = data.camera_id;
        const videoData = this.videoCanvases[cameraId];
        if (videoData) {
            // 存储原始帧尺寸用于缩放
            if (data.frame_width && data.frame_height) {
                videoData.sourceWidth = data.frame_width;
                videoData.sourceHeight = data.frame_height;
                console.log(`[updateLocalTracks] 设置 ${cameraId} 帧尺寸: ${data.frame_width}x${data.frame_height}`);
            } else {
                console.log(`[updateLocalTracks] ${cameraId} 缺少帧尺寸信息:`, data);
            }
            
            // 强制立即重绘边界框（使用新的尺寸信息）
            if (videoData.tracks && videoData.tracks.length > 0) {
                this.drawVideoOverlays();
            }
            
            // 更新轨迹数据，支持tracks和global_tracks
            const newTracks = data.tracks || data.global_tracks || [];
            
            // 去重：按global_id或local_track_id去重
            const uniqueTracks = [];
            const seenIds = new Set();
            
            newTracks.forEach(track => {
                const id = track.global_id || track.local_track_id;
                if (!seenIds.has(id)) {
                    seenIds.add(id);
                    uniqueTracks.push(track);
                }
            });
            
            videoData.tracks = uniqueTracks;
            
            console.log(`[updateLocalTracks] ${cameraId} 轨迹更新:`, {
                tracks_count: videoData.tracks.length,
                sourceWidth: videoData.sourceWidth,
                sourceHeight: videoData.sourceHeight,
                has_frame_size: !!(data.frame_width && data.frame_height)
            });
            
            if (videoData.tracks.length > 0) {
                console.log(`[updateLocalTracks] 更新摄像头 ${cameraId} 的 ${videoData.tracks.length} 个轨迹，第一个:`, videoData.tracks[0]);
            }
        } else {
            console.log(`[updateLocalTracks] 找不到摄像头 ${cameraId} 的videoData`);
        }
    }
    
    startDetectionPolling() {
        console.log('🔄 启动检测数据轮询');
        console.log('📷 可用摄像头:', Object.keys(this.cameras));
        console.log('🎥 初始化的videoCanvases:', Object.keys(this.videoCanvases));
        
        // 每100ms轮询一次检测数据 (提高响应性)
        setInterval(async () => {
            const cameraIds = Object.keys(this.cameras);
            for (const cameraId of cameraIds) {
                try {
                    const response = await fetch(`/api/cameras/${cameraId}/detections`);
                    if (response.ok) {
                        const data = await response.json();
                        // 始终更新轨迹数据，包括空数据（清空旧轨迹）
                        this.updateLocalTracks({
                            camera_id: cameraId,
                            global_tracks: data.global_tracks || [],
                            timestamp: data.timestamp,
                            frame_width: data.frame_width,
                            frame_height: data.frame_height
                        });
                        
                        if (data.global_tracks && data.global_tracks.length > 0) {
                            console.log(`📊 轮询到 ${cameraId} 的 ${data.global_tracks.length} 个检测，时间戳: ${data.timestamp}`);
                            console.log(`📊 第一个检测:`, data.global_tracks[0]);
                        } else {
                            console.log(`📊 ${cameraId} 没有检测数据，清空旧轨迹`);
                        }
                    }
                } catch (error) {
                    console.error(`❌ 轮询摄像头 ${cameraId} 检测数据失败:`, error);
                }
            }
        }, 100); // 100ms轮询间隔，进一步提高响应速度
    }
    
    startTrajectoryPolling() {
        console.log('🗺️ 轨迹数据现在通过WebSocket获取，不再使用轮询');
        // 清理旧的轨迹数据，避免显示过时信息
        this.clearAllTrajectories();
    }
    
    clearAllTrajectories() {
        console.log('🧹 清理所有旧轨迹数据');
        this.trajectories = {};
        this.personTracks = {};
    }
    
    testBBoxDrawing() {
        console.log('🧪 测试包围盒绘制');
        
        // 检查Canvas状态
        Object.entries(this.videoCanvases).forEach(([cameraId, canvasData]) => {
            const { overlayCanvas, overlayCtx } = canvasData;
            console.log(`🎥 ${cameraId} Canvas状态:`, {
                width: overlayCanvas.width,
                height: overlayCanvas.height,
                offsetWidth: overlayCanvas.offsetWidth,
                offsetHeight: overlayCanvas.offsetHeight,
                style: overlayCanvas.style.cssText
            });
        });
        
        // 删除测试数据干扰，使用真实数据流
    }
}

// 启动应用
document.addEventListener('DOMContentLoaded', () => {
    window.mallFlowApp = new MallFlowApp();
});