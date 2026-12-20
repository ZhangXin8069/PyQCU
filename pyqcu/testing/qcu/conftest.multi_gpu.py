"""Test-only multi-thread multi-GPU Legacy MG consistency checks.

Production CUDA topology is one Python process = one MPI rank = one device.
This conftest explicitly opts into ``MultiGpuMultigrid`` and is not a launch
template for production programs.
"""

from pyqcu.testing import test_multi_gpu_multigrid

def main():
    # 3 GPUs on this machine: from torch's view device 0=V100-32GB, 1/2=P100-16GB
    test_multi_gpu_multigrid(
        nthreads=3, lat_size=[8, 8, 8, 16], mass=0.05, atol=1e-6,
        num_levels=2, tol=3e-5, verbose=True)  # dev87: measured stop-point dispersion across architectures under relative stopping is 1.0e-5; calibration tolerance
    # Independent-problem mode (each thread uses a different seed for throughput parallelism; small lattice for quick validation)
    test_multi_gpu_multigrid(
        nthreads=3, lat_size=[4, 4, 4, 8], mass=0.05, atol=1e-6,
        num_levels=2, tol=1e-5, verbose=False, independent_problems=True)


if __name__ == "__main__":
    main()
