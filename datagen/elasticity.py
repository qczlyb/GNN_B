from typing_extensions import override
import uuid
from pathlib import Path
import sys
import os

# 引入 Firedrake 和 Gmsh
from firedrake import *
import gmsh

import hydra
import numpy as np
import scipy.sparse as sp
from scipy.io import mmwrite
import pyamg
from loguru import logger
from tqdm import trange

# 保持原有路径引用
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neural_cg.datagen_helper import DatagenBase

# ==========================================
# 1. 几何与网格生成模块 (无绘图)
# ==========================================

def generate_random_star_shape(n_vertices=100, radius=1.0, seed=None):
    """
    生成随机星形多边形顶点。
    """
    if seed is not None:
        # 使用局部随机状态，避免影响全局随机流
        local_rng = np.random.RandomState(seed)
    else:
        local_rng = np.random
    
    theta = np.linspace(0, 2*np.pi, n_vertices, endpoint=False)
    r = radius * np.ones_like(theta)
    
    # 使用低频模式保证平滑
    n_modes = 6 
    noise_level = 0.15 * radius
    
    for k in range(1, n_modes + 1):
        # 随机系数
        a_k = local_rng.uniform(-1, 1) * noise_level / k
        b_k = local_rng.uniform(-1, 1) * noise_level / k
        r += a_k * np.cos(k * theta) + b_k * np.sin(k * theta)
    
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack((x, y))

def generate_mesh_with_gmsh(vertices, h_size, mesh_filename_prefix="temp_poly"):
    """
    使用 Gmsh 生成网格并加载到 Firedrake
    为了防止多进程冲突或文件残留，使用唯一文件名
    """
    unique_name = f"{mesh_filename_prefix}_{uuid.uuid4().hex}"
    msh_file = f"{unique_name}.msh"

    # 初始化 Gmsh
    if not gmsh.is_initialized():
        gmsh.initialize()
    
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.model.add(unique_name)

    # 1. 添加顶点
    p_tags = []
    for (x, y) in vertices:
        p = gmsh.model.geo.addPoint(x, y, 0, h_size)
        p_tags.append(p)

    # 2. 添加线段
    l_tags = []
    n_points = len(p_tags)
    for i in range(n_points):
        l = gmsh.model.geo.addLine(p_tags[i], p_tags[(i+1) % n_points])
        l_tags.append(l)

    # 3. 构建曲面
    cl = gmsh.model.geo.addCurveLoop(l_tags)
    s = gmsh.model.geo.addPlaneSurface([cl])

    # 4. 物理组标记 (Firedrake 必须)
    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [s], 1) # 域
    gmsh.model.addPhysicalGroup(1, l_tags, 1) # 边界

    # 5. 生成网格
    gmsh.model.mesh.generate(2)
    gmsh.write(msh_file)
    
    # 清理当前模型以释放内存
    gmsh.model.remove()
    try:
        mesh = Mesh(msh_file)
    finally:
        # 加载后删除临时文件
        if os.path.exists(msh_file):
            os.remove(msh_file)
            
    return mesh

# ==========================================
# 2. elasticity 矩阵生成逻辑
# ==========================================

def generate_elasticity_matrix(seed, h_size=0.05, k_val=25.0, degree=2):
    """
    生成 elasticity 方程的离散矩阵 A (Scipy CSR 格式)
    """
    # 1. 生成随机几何
    vertices = generate_random_star_shape(n_vertices=80, radius=1.0, seed=seed)
    
    # 2. 生成网格
    mesh = generate_mesh_with_gmsh(vertices, h_size)
    
    # 3. 定义 Firedrake 变分问题
    V = VectorFunctionSpace(mesh, "CG", 1)
    u, v = TrialFunction(V), TestFunction(V)

    # 物理参数 (极难收敛设置)
    E = 1000.0
    k1 = np.random.uniform(low=0.499, high=0.4999)
    nu = k1  # 近不可压缩 -> 导致条件数恶化
    mu = Constant(E / (2 * (1 + nu)))
    lmbda = Constant(E * nu / ((1 + nu) * (1 - 2 * nu)))

    # 变分形式
    def epsilon(u): return 0.5 * (grad(u) + grad(u).T)
    def sigma(u): return lmbda * div(u) * Identity(2) + 2 * mu * epsilon(u)

    f = Constant((0, -10))
    a = inner(sigma(u), epsilon(v)) * dx
    bcs = DirichletBC(V, Constant((0, 0)), "on_boundary")
    
    # 4. 组装矩阵
    # Firedrake 组装得到的是 PETSc 矩阵
    A_petsc = assemble(a, bcs=bcs)
    
    # 5. 将 PETSc 矩阵转换为 Scipy CSR 矩阵
    # 获取底层 PETSc Mat 对象
    mat = A_petsc.M.handle
    
    # 提取 CSR 数据
    indptr, indices, data = mat.getValuesCSR()
    
    # 构建 Scipy 矩阵
    A_scipy = sp.csr_matrix((data, indices, indptr), shape=mat.getSize())
    
    return A_scipy

# ==========================================
# 3. 数据生成类
# ==========================================

class SyntheticDatagen(DatagenBase):
    def __init__(self, config):
        super().__init__(**config.basic)

        self.random_state = config.random_state
        # 这里我们可以复用 config 中的 sparsity 或 algebra 参数来控制网格尺寸
        # 或者如果有专门的 physics config，从那里读取
        # 为了演示，这里假设 algebra.epsilon 用来控制 k，或者使用默认值
        self.k_val = 25.0 
        self.h_size = 0.05 # 网格越细，矩阵越大
        
        self.rng = np.random.RandomState(self.random_state)
        
        # 创建 agg_path
        self.aggo_path = Path(self.prefix) / "aggo"
        self.aggo_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Aggregation matrices will be saved in: {self.aggo_path}")


    def step(self):
        """
        生成 elasticity 矩阵 A 和对应的插值算子 B
        """
        # 生成一个基于当前 RNG 的种子，确保几何形状随机但可复现
        seed = self.rng.randint(0, 2**31)
        
        # 1. 生成 elasticity 离散矩阵 (CSR 格式)
        # 注意：矩阵大小不再由 msize 直接指定，而是由几何和 h_size 决定
        try:
            A_csr = generate_elasticity_matrix(
                seed=seed, 
                h_size=self.h_size, 
                k_val=self.k_val
            )
        except Exception as e:
            logger.error(f"Error generating mesh/matrix with seed {seed}: {e}")
            # 如果生成失败（例如网格极其糟糕），可以递归重试或跳过，这里简单抛出
            raise e
        return A_csr, None, None, None

# ==========================================
# 4. Main 入口
# ==========================================

@hydra.main(config_path="config", config_name="elasticity", version_base="1.3")
def main(cfg):
    print(cfg)
    
    # 确保 Gmsh 只初始化一次 (如果在 step 内部频繁 init 可能会慢，
    # 但为了安全起见，我们在 generate_mesh_with_gmsh 里做了检测)
    gmsh.initialize()
    
    try:
        datagen = SyntheticDatagen(cfg)
        datagen.generate()
    finally:
        # 脚本结束时关闭 Gmsh
        if gmsh.is_initialized():
            gmsh.finalize()

if __name__ == "__main__":
    main()