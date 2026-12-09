
from typing_extensions import override
import uuid
from pathlib import Path

import hydra
import numpy as np
import scipy.sparse as sp
from scipy.io import mmwrite
import pyamg
from loguru import logger
from tqdm import trange
from pyamg.aggregation.aggregate import standard_aggregation
import pyamg

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neural_cg.datagen_helper import DatagenBase


def generate_spd_sparse_matrix(n, sparsity=0.01, condition_amplifier=1e-6, random_state=None):
    rng = np.random.default_rng(random_state)

    # Step 1: Generate a sparse random matrix M
    M = sp.random(n, n, density=sparsity, format='csr', random_state=rng)
    M.data = (M.data - 0.5) * 2  # Scale to [-1, 1]

    # Step 2: Make the matrix more ill-conditioned
    # Apply column scaling to introduce anisotropy
    scaling = np.linspace(1, condition_amplifier, n)
    D = sp.diags(scaling)
    M = D @ M  # Right-multiply to skew column scales

    # Step 3: Form A = MᵀM + αI to ensure SPD
    A = M.T @ M
    A += sp.eye(n) * condition_amplifier  # Small regularizer to ensure strict SPD

    return A

class SyntheticDatagen(DatagenBase):
    def __init__(self, config):
        super().__init__(**config.basic)

        self.random_state = config.random_state
        self.sparsity = config.sparsity
        self.alpha = config.algebra.epsilon
        self.lower_size = config.algebra.low
        self.upper_size = config.algebra.high
        self.rng = np.random.RandomState(self.random_state)
        
        # 创建 agg_path
        self.aggo_path = Path(self.prefix) / "aggo"
        self.aggo_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Aggregation matrices will be saved in: {self.aggo_path}")


    def step(self):
        """
        生成 A 和 B 矩阵
        """
        msize = np.random.randint(self.lower_size, 1 + self.upper_size)
        seed = self.rng.randint(0, 2**31)
        A = generate_spd_sparse_matrix(
            n=msize,
            sparsity=self.sparsity,
            condition_amplifier=self.alpha,
            random_state=seed,
        )
        
        A_csr = A.tocsr()
        #aggo = standard_aggregation(A_csr)[0]
        #B_smoothed = smooth_prolongator(aggo, A_csr)
        #B = B_smoothed.tocoo() # n x n_c

        ml = pyamg.smoothed_aggregation_solver(A_csr, max_levels=2)
        
        # 2. 从层级中提取插值算子 (P)
        #    ml.levels[0] 是细网格层
        #    ml.levels[0].P 是从粗网格(level 1)到细网格(level 0)的插值算子
        B_interpolator = ml.levels[0].P
        
        # 3. 转换为 COO 格式
        B = B_interpolator.tocoo() # n x n_c
        
        
        return A, None, None, None, B



@hydra.main(config_path="config", config_name="synthetic", version_base="1.3")
def main(cfg):
    print(cfg)
    datagen = SyntheticDatagen(cfg)
    datagen.generate()

if __name__ == "__main__":
    main()