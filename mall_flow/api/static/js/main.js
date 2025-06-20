// Mall Flow 前端JavaScript

class MallFlowApp {
    constructor() {
        this.websocket = null;
        this.cameras = {};
        this.trajectories = [];
        this.maxTrajectoryLength = 50;
        this.showHeatmap = false;
        this.charts = {};
        
        // Canvas相关
        this.mapCanvas = null;
        this.mapCtx = null;
        this.videoCanvases = {};
        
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
        
        Object.entries(this.cameras).forEach(([cameraId, config]) => {
            const videoContainer = document.createElement('div');
            videoContainer.className = 'video-stream';
            
            const canvas = document.createElement('canvas');
            canvas.width = 640;
            canvas.height = 480;
            canvas.id = `camera-${cameraId}`;
            
            const overlay = document.createElement('div');
            overlay.className = 'video-overlay';
            overlay.textContent = cameraId;
            
            videoContainer.appendChild(canvas);
            videoContainer.appendChild(overlay);
            videoGrid.appendChild(videoContainer);
            
            this.videoCanvases[cameraId] = {
                canvas: canvas,
                ctx: canvas.getContext('2d'),
                detections: []
            };
        });
    }
    
    initWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        
        console.log('🔌 连接WebSocket:', wsUrl);
        
        this.websocket = new WebSocket(wsUrl);
        
        // 添加调试信息
        console.log('📊 当前摄像头配置:', this.cameras);
        
        this.websocket.onopen = () => {
            console.log('✅ WebSocket连接成功');
            this.updateConnectionStatus(true);
        };
        
        this.websocket.onmessage = (event) => {
            try {
                const message = JSON.parse(event.data);
                console.log('📨 收到WebSocket消息:', message.type, message.data);
                this.handleWebSocketMessage(message);
            } catch (error) {
                console.error('❌ WebSocket消息解析失败:', error);
            }
        };
        
        this.websocket.onclose = () => {
            console.log('🔌 WebSocket连接关闭');
            this.updateConnectionStatus(false);
            
            // 重连
            setTimeout(() => {
                console.log('🔄 尝试重连WebSocket...');
                this.initWebSocket();
            }, 5000);
        };
        
        this.websocket.onerror = (error) => {
            console.error('❌ WebSocket错误:', error);
            this.updateConnectionStatus(false);
        };
    }
    
    handleWebSocketMessage(message) {
        switch (message.type) {
            case 'initial_data':
            case 'analytics_update':
                this.updateAnalyticsData(message.data);
                break;
            case 'detection_update':
                this.updateDetections(message.data);
                break;
            case 'trajectory_update':
                this.updateTrajectories(message.data);
                break;
            default:
                console.log('📨 未知消息类型:', message.type);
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
    
    updateDetections(data) {
        if (!data.camera_id || !this.videoCanvases[data.camera_id]) return;
        
        const videoData = this.videoCanvases[data.camera_id];
        videoData.detections = data.detections || [];
        
        // 如果有帧数据，更新视频
        if (data.frame) {
            this.updateVideoFrame(data.camera_id, data.frame);
        }
    }
    
    updateVideoFrame(cameraId, frameData) {
        const videoData = this.videoCanvases[cameraId];
        if (!videoData) {
            console.error(`❌ 没有找到摄像头 ${cameraId} 的视频画布`);
            return;
        }
        
        try {
            // 解码base64图像
            const img = new Image();
            
            img.onload = () => {
                const { canvas, ctx } = videoData;
                
                // 清除画布
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                
                // 绘制图像
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                
                // 绘制检测框
                this.drawDetections(ctx, videoData.detections, canvas.width, canvas.height);
            };
            
            img.onerror = (error) => {
                console.error(`❌ 图像加载失败 (${cameraId}):`, error);
            };
            
            img.src = `data:image/jpeg;base64,${frameData}`;
            
        } catch (error) {
            console.error(`❌ 更新视频帧失败 (${cameraId}):`, error);
        }
    }
    
    drawDetections(ctx, detections, width, height) {
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 2;
        ctx.font = '14px Arial';
        ctx.fillStyle = '#00ff00';
        
        detections.forEach(detection => {
            if (detection.bbox) {
                const [x, y, w, h] = detection.bbox;
                
                // 绘制检测框
                ctx.strokeRect(x, y, w - x, h - y);
                
                // 绘制标签
                const label = `${detection.class_name} ${(detection.confidence * 100).toFixed(1)}%`;
                ctx.fillText(label, x, y - 5);
                
                // 绘制跟踪ID
                if (detection.track_id) {
                    ctx.fillText(`ID: ${detection.track_id}`, x, y + 20);
                }
            }
        });
    }
    
    updateTrajectories(data) {
        console.log('🗺️ 更新轨迹数据:', data);
        
        if (!data.positions) {
            console.log('❌ 没有位置数据');
            return;
        }
        
        console.log('📍 位置数据数量:', data.positions.length);
        
        // 更新轨迹数据
        data.positions.forEach(pos => {
            console.log('📍 添加轨迹点:', pos);
            this.addTrajectoryPoint(pos);
        });
        
        // 限制轨迹长度
        if (this.trajectories.length > this.maxTrajectoryLength) {
            this.trajectories = this.trajectories.slice(-this.maxTrajectoryLength);
        }
        
        console.log('🗺️ 当前轨迹总数:', this.trajectories.length);
    }
    
    addTrajectoryPoint(position) {
        const existingTrajectory = this.trajectories.find(t => t.global_id === position.global_id);
        
        if (existingTrajectory) {
            existingTrajectory.points.push({
                x: position.x,
                y: position.y,
                timestamp: position.timestamp
            });
            
            // 限制单个轨迹点数
            if (existingTrajectory.points.length > 100) {
                existingTrajectory.points = existingTrajectory.points.slice(-100);
            }
        } else {
            this.trajectories.push({
                global_id: position.global_id,
                points: [{
                    x: position.x,
                    y: position.y,
                    timestamp: position.timestamp
                }],
                color: this.generateTrajectoryColor(position.global_id)
            });
        }
    }
    
    generateTrajectoryColor(globalId) {
        const colors = ['#ff4444', '#44ff44', '#4444ff', '#ffff44', '#ff44ff', '#44ffff'];
        return colors[globalId % colors.length];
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
            this.trajectories = [];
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
            this.renderTrajectoryMap();
            this.updateSystemStats();
            requestAnimationFrame(render);
        };
        render();
    }
    
    startVideoLoop() {
        const updateVideos = async () => {
            try {
                if (Object.keys(this.cameras).length === 0) {
                    console.warn('⚠️ 摄像头配置为空，等待配置加载...');
                    return;
                }
                
                // 并行获取所有摄像头帧
                const promises = Object.keys(this.cameras).map(cameraId => 
                    this.fetchCameraFrame(cameraId).catch(err => 
                        console.warn(`⚠️ 摄像头 ${cameraId} 获取失败:`, err)
                    )
                );
                
                await Promise.allSettled(promises);
                
            } catch (error) {
                console.error('📹 视频更新失败:', error);
            }
            
            // 1秒更新一次视频帧，确保实时性
            setTimeout(updateVideos, 1000);
        };
        
        console.log('🎬 启动视频更新循环');
        updateVideos();
    }
    
    async fetchCameraFrame(cameraId) {
        try {
            // 添加缓存破坏参数确保获取最新帧
            const timestamp = Date.now();
            const response = await fetch(`/api/cameras/${cameraId}/frame?t=${timestamp}`, {
                cache: 'no-cache'
            });
            
            if (!response.ok) {
                console.log(`📹 摄像头 ${cameraId} 暂无数据 (${response.status})`);
                return;
            }
            
            const data = await response.json();
            
            if (data.frame) {
                this.updateVideoFrame(cameraId, data.frame);
            } else {
                console.warn(`⚠️ 摄像头 ${cameraId} 没有帧数据`);
            }
            
            if (data.detections) {
                const videoData = this.videoCanvases[cameraId];
                if (videoData) {
                    videoData.detections = data.detections;
                }
            }
            
        } catch (error) {
            console.error(`❌ 获取摄像头 ${cameraId} 帧失败:`, error);
        }
    }
    
    renderTrajectoryMap() {
        try {
            if (!this.mapCtx || !this.floorLayout) {
                return;
            }
            
            const { width, height } = this.mapCanvas;
            const canvasWidth = width / 2;  // 因为scale(2,2)
            const canvasHeight = height / 2;
            
            // 清除画布
            this.mapCtx.clearRect(0, 0, canvasWidth, canvasHeight);
            
            // 绘制楼层布局
            if (this.floorLayout) {
                this.drawFloorLayout(canvasWidth, canvasHeight);
            }
            
            // 绘制轨迹
            if (this.trajectories && this.trajectories.length > 0) {
                this.drawTrajectories(canvasWidth, canvasHeight);
            }
            
            // 绘制热力图
            if (this.showHeatmap && this.trajectories) {
                this.drawHeatmap(canvasWidth, canvasHeight);
            }
        } catch (error) {
            console.error('❌ 渲染轨迹地图失败:', error);
        }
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
        
        this.trajectories.forEach(trajectory => {
            if (trajectory.points.length < 2) return;
            
            this.mapCtx.strokeStyle = trajectory.color;
            this.mapCtx.lineWidth = 2;
            this.mapCtx.beginPath();
            
            trajectory.points.forEach((point, index) => {
                const canvasX = point.x * scaleX;
                const canvasY = point.y * scaleY;
                
                if (index === 0) {
                    this.mapCtx.moveTo(canvasX, canvasY);
                } else {
                    this.mapCtx.lineTo(canvasX, canvasY);
                }
            });
            
            this.mapCtx.stroke();
            
            // 绘制起点和终点
            const firstPoint = trajectory.points[0];
            const lastPoint = trajectory.points[trajectory.points.length - 1];
            
            // 起点 (绿色)
            this.mapCtx.fillStyle = '#27ae60';
            this.mapCtx.beginPath();
            this.mapCtx.arc(firstPoint.x * scaleX, firstPoint.y * scaleY, 4, 0, 2 * Math.PI);
            this.mapCtx.fill();
            
            // 终点 (红色)
            this.mapCtx.fillStyle = '#e74c3c';
            this.mapCtx.beginPath();
            this.mapCtx.arc(lastPoint.x * scaleX, lastPoint.y * scaleY, 4, 0, 2 * Math.PI);
            this.mapCtx.fill();
            
            // 绘制ID
            this.mapCtx.fillStyle = '#2c3e50';
            this.mapCtx.font = '10px Arial';
            this.mapCtx.fillText(`ID:${trajectory.global_id}`, lastPoint.x * scaleX + 6, lastPoint.y * scaleY - 6);
        });
    }
    
    drawHeatmap(canvasWidth, canvasHeight) {
        // 简单的热力图实现
        const { width: layoutWidth, height: layoutHeight } = this.floorLayout;
        const scaleX = canvasWidth / layoutWidth;
        const scaleY = canvasHeight / layoutHeight;
        
        // 创建热力图数据
        const heatmapData = {};
        
        this.trajectories.forEach(trajectory => {
            trajectory.points.forEach(point => {
                const gridX = Math.floor(point.x / 2);
                const gridY = Math.floor(point.y / 2);
                const key = `${gridX},${gridY}`;
                
                heatmapData[key] = (heatmapData[key] || 0) + 1;
            });
        });
        
        // 绘制热力图
        Object.entries(heatmapData).forEach(([key, count]) => {
            const [gridX, gridY] = key.split(',').map(Number);
            const canvasX = gridX * 2 * scaleX;
            const canvasY = gridY * 2 * scaleY;
            
            const alpha = Math.min(count / 10, 0.8);
            this.mapCtx.fillStyle = `rgba(255, 0, 0, ${alpha})`;
            this.mapCtx.fillRect(canvasX, canvasY, 2 * scaleX, 2 * scaleY);
        });
    }
    
    async updateSystemStats() {
        try {
            const response = await fetch('/api/stats');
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
                    <span class="stat-value">${this.trajectories.length}</span>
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