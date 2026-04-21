"""
低秩分解模块 (Low-Rank Decomposition)

将大矩阵分解为两个小矩阵，减少参数数量。
基于 SVD (Singular Value Decomposition) 或随机投影。

压缩原理：
- 原始矩阵 W: (M, N) → M*N 参数
- 分解后: W ≈ U (M, R) × V (R, N) → (M+R)*R 参数
- 压缩比: M*N / ((M+R)*R) ≈ M*N / (R*(M+N))

当 R = 0.7 * min(M, N) 时，压缩比约 2.5~3x
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


@dataclass
class LowRankConfig:
    """低秩分解配置"""
    rank_ratio: float = 0.7  # 保留的秩比例 (0.0~1.0)
    min_rank: int = 16       # 最小秩
    max_rank: int = 512      # 最大秩
    use_random: bool = False  # 是否使用随机投影 (更快，精度略低)
    seed: int = 42           # 随机种子


class LowRankDecomposition:
    """
    低秩分解模块
    
    支持两种分解方式：
    1. SVD 分解：精确，保留主要成分
    2. 随机投影：快速，适合大矩阵
    """
    
    def __init__(self, config: Optional[LowRankConfig] = None):
        self.config = config or LowRankConfig()
        self._init_rng()
    
    def _init_rng(self):
        """初始化随机数生成器"""
        self.rng = np.random.RandomState(self.config.seed)
        torch.manual_seed(self.config.seed)
    
    def compute_rank(self, M: int, N: int) -> int:
        """计算目标秩"""
        if M <= 0 or N <= 0:
            raise ValueError("Matrix dimensions must be positive")

        base_rank = int(min(M, N) * self.config.rank_ratio)
        target_rank = max(self.config.min_rank, min(base_rank, self.config.max_rank))
        return min(target_rank, min(M, N))
    
    def decompose_svd(self, matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        SVD 分解
        
        Args:
            matrix: 原始矩阵 (M, N)
            
        Returns:
            U: (M, R) 左奇异向量
            S: (R,) 奇异值
            Vh: (R, N) 右奇异向量的转置
        """
        M, N = matrix.shape
        R = self.compute_rank(M, N)
        
        # SVD 分解
        U, S, Vh = torch.linalg.svd(matrix, full_matrices=False)
        
        # 保留前 R 个奇异值
        U_reduced = U[:, :R]
        S_reduced = S[:R]
        Vh_reduced = Vh[:R, :]
        
        return U_reduced, S_reduced, Vh_reduced
    
    def decompose_random(self, matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        随机投影分解 (Johnson-Lindenstrauss 引理)
        
        Args:
            matrix: 原始矩阵 (M, N)
            
        Returns:
            U: (M, R) 原始矩阵
            V: (R, N) 投影矩阵
        """
        M, N = matrix.shape
        R = self.compute_rank(M, N)
        
        # 生成随机投影矩阵
        projection = torch.randn(R, N, device=matrix.device) / math.sqrt(N)
        
        # 投影
        U = matrix @ projection.t()  # (M, R)
        V = projection  # (R, N)
        
        return U, V
    
    def decompose(self, matrix: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        执行低秩分解
        
        Args:
            matrix: 原始矩阵 (M, N)
            
        Returns:
            分解后的矩阵元组
            SVD: (U, S, Vh)
            Random: (U, V)
        """
        if self.config.use_random:
            return self.decompose_random(matrix)
        else:
            return self.decompose_svd(matrix)
    
    def reconstruct(self, factors: Tuple[torch.Tensor, ...], method: str = 'svd') -> torch.Tensor:
        """
        重建原始矩阵
        
        Args:
            factors: 分解后的矩阵元组
            method: 重建方法 ('svd' 或 'random')
            
        Returns:
            重建的矩阵 (M, N)
        """
        if method == 'svd':
            U, S, Vh = factors
            return U @ torch.diag(S) @ Vh
        elif method == 'random':
            U, V = factors
            return U @ V
        else:
            raise ValueError(f"Unknown reconstruction method: {method}")
    
    def get_compression_ratio(self, matrix: torch.Tensor) -> float:
        """计算压缩比"""
        M, N = matrix.shape
        R = self.compute_rank(M, N)
        original_size = M * N
        compressed_size = M * R + R * N + R  # U + S + Vh
        return original_size / compressed_size


# 测试
if __name__ == "__main__":
    matrix = torch.randn(1024, 1024)

    svd_decomposer = LowRankDecomposition(LowRankConfig(rank_ratio=0.7))
    svd_factors = svd_decomposer.decompose(matrix)
    svd_reconstructed = svd_decomposer.reconstruct(svd_factors, "svd")
    svd_error = torch.norm(matrix - svd_reconstructed) / torch.norm(matrix)
    print(f"SVD 分解误差: {svd_error:.6f}")

    random_decomposer = LowRankDecomposition(
        LowRankConfig(rank_ratio=0.7, use_random=True)
    )
    random_factors = random_decomposer.decompose(matrix)
    random_reconstructed = random_decomposer.reconstruct(random_factors, "random")
    random_error = torch.norm(matrix - random_reconstructed) / torch.norm(matrix)
    print(f"随机投影误差: {random_error:.6f}")

    ratio = svd_decomposer.get_compression_ratio(matrix)
    print(f"压缩比: {ratio:.2f}x")
