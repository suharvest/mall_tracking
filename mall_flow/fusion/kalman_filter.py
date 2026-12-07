import numpy as np
from typing import Optional

class KalmanFilter:
    """
    一个简单的二维匀速运动卡尔曼滤波器。
    状态向量 state (x) = [x, y, vx, vy]^T
    """
    def __init__(self, dt: float = 1.0, u: float = 0, std_acc: float = 1.0, std_meas: float = 1.0):
        """
        :param dt: 采样时间 (s)
        :param u: 控制输入（加速度），这里简化为0
        :param std_acc: 过程噪声标准差 (m/s^2)
        :param std_meas: 测量噪声标准差 (m)
        """
        self.dt = dt
        self.u = u
        self.std_acc = std_acc
        self.std_meas = std_meas

        # 状态转移矩阵 A
        self.A = np.array([[1, 0, self.dt, 0],
                           [0, 1, 0, self.dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])

        # 控制输入矩阵 B (此处未使用)
        self.B = np.array([[(self.dt**2)/2, 0],
                           [0, (self.dt**2)/2],
                           [self.dt, 0],
                           [0, self.dt]])

        # 测量矩阵 H
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])

        # 过程噪声协方差矩阵 Q
        self.Q = np.array([[(self.dt**4)/4, 0, (self.dt**3)/2, 0],
                           [0, (self.dt**4)/4, 0, (self.dt**3)/2],
                           [(self.dt**3)/2, 0, self.dt**2, 0],
                           [0, (self.dt**3)/2, 0, self.dt**2]]) * self.std_acc**2

        # 测量噪声协方差矩阵 R
        self.R = np.array([[self.std_meas**2, 0],
                           [0, self.std_meas**2]])

        # 状态向量 x (初始状态)
        self.x = np.zeros((4, 1))

        # 状态协方差矩阵 P (初始位置误差~1m，速度误差~1.4m/s，避免首帧predict方差爆炸)
        self.P = np.diag([1.0, 1.0, 2.0, 2.0])

    def predict(self, dt: Optional[float] = None) -> np.ndarray:
        """
        预测下一状态
        """
        if dt is not None:
            dt = float(np.clip(dt, 1e-3, 5.0))
        if dt is not None and dt != self.dt:
            # 如果提供了动态的dt，需要更新A和Q矩阵
            self.dt = dt
            self.A = np.array([[1, 0, self.dt, 0], [0, 1, 0, self.dt], [0, 0, 1, 0], [0, 0, 0, 1]])
            self.Q = np.array([[(self.dt**4)/4, 0, (self.dt**3)/2, 0],
                               [0, (self.dt**4)/4, 0, (self.dt**3)/2],
                               [(self.dt**3)/2, 0, self.dt**2, 0],
                               [0, (self.dt**3)/2, 0, self.dt**2]]) * self.std_acc**2

        # 预测状态
        self.x = np.dot(self.A, self.x) # + np.dot(self.B, self.u)
        
        # 预测协方差
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q
        
        return self.x

    def update(
        self,
        z: np.ndarray,
        std_meas: Optional[float] = None,
        R_cov: Optional[np.ndarray] = None,
    ):
        """
        使用测量值 z 更新状态
        :param z: 测量值 [x, y]^T
        :param std_meas: 可选的各向同性测量噪声标准差 (m)
        :param R_cov: 可选的 2x2 各向异性测量协方差矩阵 (m^2)，优先于 std_meas
        """
        if R_cov is not None:
            R = np.asarray(R_cov, dtype=np.float64)
        elif std_meas is not None:
            R = np.eye(2) * (float(std_meas) ** 2)
        else:
            R = self.R

        # 计算卡尔曼增益 K
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # 更新状态
        y = z - np.dot(self.H, self.x)
        self.x = self.x + np.dot(K, y)

        # 更新协方差 (Joseph形式或标准形式，确保数值稳定)
        I = np.eye(self.H.shape[1])
        self.P = np.dot(I - np.dot(K, self.H), self.P)

    def mahalanobis_sq(self, z: np.ndarray, R_cov: np.ndarray) -> float:
        """计算测量值 z 与当前预测状态之间的马氏距离平方 d^2"""
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + np.asarray(R_cov, dtype=np.float64)
        y = z - np.dot(self.H, self.x)
        try:
            d2 = float(np.dot(y.T, np.linalg.solve(S, y)).item())
        except np.linalg.LinAlgError:
            d2 = float("inf")
        return max(0.0, d2)