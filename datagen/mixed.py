from pathlib import Path
import sys

import gmsh
import hydra
import numpy as np
from loguru import logger

DATAGEN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DATAGEN_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(DATAGEN_DIR) not in sys.path:
    sys.path.insert(0, str(DATAGEN_DIR))

from anisotropy import generate_anisotropy_matrix
from elasticity import generate_elasticity_matrix
from maxwell import generate_elasticity_matrix as generate_maxwell_matrix
from synthetic import generate_spd_sparse_matrix
from neural_cg.datagen_helper import DatagenBase


class MixedDatagen(DatagenBase):
    SAMPLES_PER_KIND = 200
    KIND_ORDER = ("anisotropy", "elasticity", "maxwell", "synthetic")

    def __init__(self, config):
        super().__init__(**config.basic)

        self.random_state = config.random_state
        self.rng = np.random.RandomState(self.random_state)

        self.syn_sparsity = config.synthetic.sparsity
        self.syn_low = config.synthetic.algebra.low
        self.syn_high = config.synthetic.algebra.high
        self.syn_eps = config.synthetic.algebra.epsilon

        self.h_size = config.physics.h_size
        self.k_val = 25.0

        expected_count = self.SAMPLES_PER_KIND * len(self.KIND_ORDER)
        if self.max_count != expected_count:
            logger.warning(
                "MixedDatagen expects {} samples ({} kinds x {} each), but config has max_count={}.",
                expected_count,
                len(self.KIND_ORDER),
                self.SAMPLES_PER_KIND,
                self.max_count,
            )

        logger.info(
            "Mixed generation order: {}. No interpolation/aggregation matrix B will be generated.",
            " -> ".join(self.KIND_ORDER),
        )

    def prepare(self):
        super().prepare()

        aggo_dir = self.path / "aggo"
        stale_aggos = list(aggo_dir.glob("*.mtx"))
        for aggo_file in stale_aggos:
            aggo_file.unlink()

        if stale_aggos:
            logger.info("Removed {} stale aggregation files from {}.", len(stale_aggos), aggo_dir)

    def _kind_for_current_count(self):
        kind_id = self.current_count // self.SAMPLES_PER_KIND
        if kind_id >= len(self.KIND_ORDER):
            raise RuntimeError(
                f"current_count={self.current_count} exceeds the configured mixed dataset "
                f"size of {len(self.KIND_ORDER) * self.SAMPLES_PER_KIND}."
            )
        return self.KIND_ORDER[kind_id], self.current_count % self.SAMPLES_PER_KIND

    def _generate_synthetic(self, seed):
        msize = self.rng.randint(self.syn_low, 1 + self.syn_high)
        return generate_spd_sparse_matrix(
            n=msize,
            sparsity=self.syn_sparsity,
            condition_amplifier=self.syn_eps,
            random_state=seed,
        ).tocsr()

    def _generate_anisotropy(self, seed):
        np.random.seed(seed)
        return generate_anisotropy_matrix(seed=seed, h_size=self.h_size).tocsr()

    def _generate_elasticity(self, seed):
        np.random.seed(seed)
        return generate_elasticity_matrix(
            seed=seed,
            h_size=self.h_size,
            k_val=self.k_val,
        ).tocsr()

    def _generate_maxwell(self, seed):
        np.random.seed(seed)
        return generate_maxwell_matrix(
            seed=seed,
            h_size=self.h_size,
            k_val=self.k_val,
        ).tocsr()

    def step(self):
        kind, local_count = self._kind_for_current_count()
        if local_count == 0:
            logger.info(
                "Generating {} samples [{}-{}]...",
                kind,
                self.current_count,
                self.current_count + self.SAMPLES_PER_KIND - 1,
            )

        seed = self.rng.randint(0, 2**31)
        generators = {
            "anisotropy": self._generate_anisotropy,
            "elasticity": self._generate_elasticity,
            "maxwell": self._generate_maxwell,
            "synthetic": self._generate_synthetic,
        }
        A_csr = generators[kind](seed)

        return A_csr, None, None, None


@hydra.main(config_path="config", config_name="mixed", version_base="1.3")
def main(cfg):
    print(cfg)
    if not gmsh.is_initialized():
        gmsh.initialize()

    try:
        datagen = MixedDatagen(cfg)
        datagen.generate()
    finally:
        if gmsh.is_initialized():
            gmsh.finalize()


if __name__ == "__main__":
    main()
