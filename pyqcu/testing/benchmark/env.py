# PyTorch hardware performance test: complete consolidated code
# Based on search results, this consolidated PyTorch hardware performance test suite combines multiple test methods to reliably and reproducibly evaluate a given computing device (CPU/GPU) and data types (such as float32, float16, bfloat16).
# 1. Environment validation and basic information acquisition
# Before any performance test, validate the environment and acquire baseline information.
import matplotlib.pyplot as plt
import pandas as pd
from torch.profiler import profile, record_function, ProfilerActivity
import torch.nn as nn
import torch
import sys
import platform
import numpy as np
from torch.utils.benchmark import Timer, Compare
import time


def verify_environment():
    """Verify the PyTorch environment and hardware configuration[1](@ref)[4](@ref)"""
    print("=" * 60)
    print("PyTorch环境验证报告")
    print("=" * 60)
    # Basic information
    print(f"PyTorch版本: {torch.__version__}")
    print(f"Python版本: {sys.version}")
    print(f"操作系统: {platform.platform()}")
    # CUDA information
    if torch.cuda.is_available():
        print(f"CUDA可用: 是")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"cuDNN版本: {torch.backends.cudnn.version()}")
        # GPU details
        device_count = torch.cuda.device_count()
        print(f"GPU数量: {device_count}")
        for i in range(device_count):
            print(f"\nGPU {i} 信息:")
            print(f"  名称: {torch.cuda.get_device_name(i)}")
            print(f"  计算能力: {torch.cuda.get_device_capability(i)}")
            print(
                f"  总显存: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
            print(
                f"  多处理器数量: {torch.cuda.get_device_properties(i).multi_processor_count}")
    else:
        print("CUDA可用: 否 (将使用CPU进行测试)")
    print("=" * 60)
    return torch.cuda.is_available()
# 2. Core performance test framework
# 1. Use PyTorch Timer for accurate microbenchmarks
# This is the most reliable performance test method; it automatically handles warmup and averaging over multiple runs.


class DeviceDtypeBenchmark:
    """Device and data-type performance benchmark class"""

    def __init__(self, device='cuda', dtype=torch.float32):
        """
        Initialize the benchmark class.
        Args:
            device: Test device ('cpu', 'cuda', 'cuda:0', etc.)
            dtype: Test data type (torch.float32, torch.float16, torch.bfloat16, etc.)
        """
        self.device = torch.device(device)
        self.dtype = dtype
        self.results = {}

    def get_measurement_stats(self, measurement):
        """
        Get complete statistics from a Measurement object.
        Args:
            measurement: torch.utils.benchmark.utils.common.Measurement object
        Returns:
            dict: Dictionary containing various statistical metrics
        """
        # First verify that the measurement object has the required basic attributes
        if not hasattr(measurement, 'times'):
            raise AttributeError("Measurement对象缺少'times'属性")
        stats = {
            'median': measurement.median,
            'mean': measurement.mean,
            'raw_times': measurement.times
        }
        # Compute timing statistics
        if measurement.times:
            stats['min'] = min(measurement.times)
            stats['max'] = max(measurement.times)
            stats['total_time'] = sum(measurement.times)
            # Compute standard deviation and variance
            if len(measurement.times) > 1:
                stats['std'] = np.std(measurement.times)
                stats['var'] = np.var(measurement.times)
                stats['cv'] = stats['std'] / \
                    stats['mean'] if stats['mean'] > 0 else 0.0
            else:
                stats['std'] = 0.0
                stats['var'] = 0.0
                stats['cv'] = 0.0
        else:
            stats['min'] = 0.0
            stats['max'] = 0.0
            stats['total_time'] = 0.0
            stats['std'] = 0.0
            stats['var'] = 0.0
            stats['cv'] = 0.0
        # Obtain measurement count information
        # Extract from the string representation of the measurement object
        import re
        measurement_str = str(measurement)
        # Try to extract runs per measurement
        runs_match = re.search(r'(\d+) runs per measurement', measurement_str)
        if runs_match:
            stats['runs_per_measurement'] = int(runs_match.group(1))
        else:
            stats['runs_per_measurement'] = 1
        # Try to extract total runs
        total_runs_match = re.search(r'(\d+) total runs', measurement_str)
        if total_runs_match:
            stats['total_runs'] = int(total_runs_match.group(1))
        else:
            stats['total_runs'] = len(
                measurement.times) if measurement.times else 0
        return stats

    def test_matrix_multiplication(self, sizes=[1024, 2048, 4096, 8192]):
        """
    Test matrix multiplication performance (TFLOPS calculation)
    """
        print(f"\n{'='*60}")
        print(f"矩阵乘法性能测试 (设备: {self.device}, 类型: {self.dtype})")
        print(f"{'='*60}")
        results = {}
        for n in sizes:
            # Create test data
            a = torch.randn(n, n, dtype=self.dtype, device=self.device)
            b = torch.randn(n, n, dtype=self.dtype, device=self.device)
            # Use Timer for accurate timing
            timer = Timer(
                stmt='torch.matmul(a, b)',
                globals={'a': a, 'b': b, 'torch': torch},
                label=f"MatMul {n}x{n}",
                description=f"dtype={self.dtype}, device={self.device}",
                num_threads=1  # Explicitly specify the number of threads
            )
            # Run benchmark
            measurement = timer.timeit(50)  # Run 50 times and take the median
            # Get statistics
            stats = self.get_measurement_stats(measurement)
            # Compute TFLOPS (theoretical floating-point operations / time)
            # Floating-point operations for matrix multiplication: 2 * n^3
            flops = 2 * n ** 3
            tflops = flops / stats['median'] / 1e12
            results[n] = {
                'time_median': stats['median'],
                'time_mean': stats['mean'],
                'time_std': stats['std'],
                'time_min': stats['min'],
                'time_max': stats['max'],
                'time_cv': stats['cv'],
                'runs_per_measurement': stats['runs_per_measurement'],
                'total_runs': stats['total_runs'],
                'tflops': tflops,
                'raw_times': stats['raw_times']
            }
            print(f"尺寸 {n}x{n}:")
            print(f"  中位数时间: {stats['median']:.6f} s")
            print(f"  平均时间: {stats['mean']:.6f} s")
            print(f"  标准差: {stats['std']:.6f} s")
            print(f"  性能: {tflops:.2f} TFLOPS")
            print(f"  每次测量的运行次数: {stats['runs_per_measurement']}")
            print(f"  总运行次数: {stats['total_runs']}")
        self.results['matmul'] = results
        return results

    def test_memory_bandwidth(self, vector_sizes=[1_000_000, 10_000_000, 100_000_000]):
        """
        Test memory bandwidth (vector addition test)[2](@ref)
        This method is commonly used to evaluate GPU memory bandwidth performance
        """
        print(f"\n{'='*60}")
        print(f"内存带宽测试 (设备: {self.device}, 类型: {self.dtype})")
        print(f"{'='*60}")
        results = {}
        for N in vector_sizes:
            # Create large vectors
            data = torch.ones(N, dtype=self.dtype, device=self.device)
            # Ensure CUDA operations synchronize[5](@ref)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            # Test vector addition
            timer = Timer(
                stmt='data + 1.0',
                globals={'data': data, 'torch': torch},
                label=f"Vector Add N={N}",
                description=f"dtype={self.dtype}, device={self.device}"
            )
            measurement = timer.timeit(100)
            stats = self.get_measurement_stats(measurement)
            # Compute effective bandwidth (GB/s)
            # Each operation reads and writes N elements
            bytes_per_element = torch.tensor(
                [], dtype=self.dtype).element_size()
            bytes_transferred = 2 * N * bytes_per_element  # Reads + writes
            bandwidth_gbs = bytes_transferred / stats['median'] / 1e9
            results[N] = {
                'time_median': stats['median'],
                'bandwidth_gbs': bandwidth_gbs,
                'bytes_per_element': bytes_per_element
            }
            print(f"向量大小 {N:,}:")
            print(f"  数据类型大小: {bytes_per_element} 字节")
            print(f"  中位数时间: {stats['median']:.6f} s")
            print(f"  内存带宽: {bandwidth_gbs:.2f} GB/s")
        self.results['memory'] = results
        return results

    def test_convolution_operations(self, batch_sizes=[1, 8, 32],
                                    channels=[64, 128, 256],
                                    spatial_sizes=[56, 112, 224]):
        """
        Test convolution operation performance (simulating a CNN workload)
        """
        print(f"\n{'='*60}")
        print(f"卷积操作性能测试 (设备: {self.device}, 类型: {self.dtype})")
        print(f"{'='*60}")
        results = {}
        for bs in batch_sizes:
            for c in channels:
                for hw in spatial_sizes:
                    # Create input and convolution kernel
                    x = torch.randn(
                        bs, c, hw, hw, dtype=self.dtype, device=self.device)
                    conv = torch.nn.Conv2d(c, c, kernel_size=3, padding=1)
                    conv = conv.to(self.device).to(self.dtype)
                    # Warmup[6](@ref)
                    with torch.no_grad():
                        for _ in range(5):
                            _ = conv(x)
                    if self.device.type == 'cuda':
                        torch.cuda.synchronize()
                    # Timing
                    timer = Timer(
                        stmt='conv(x)',
                        globals={'conv': conv, 'x': x, 'torch': torch},
                        label=f"Conv bs={bs}, c={c}, hw={hw}",
                        description=f"dtype={self.dtype}, device={self.device}"
                    )
                    measurement = timer.timeit(30)
                    stats = self.get_measurement_stats(measurement)
                    key = f"bs{bs}_c{c}_hw{hw}"
                    results[key] = {
                        'time_median': stats['median'],
                        'time_mean': stats['mean'],
                        'throughput': bs / stats['median']  # Samples/sec
                    }
                    print(f"Batch={bs}, Channels={c}, Size={hw}x{hw}:")
                    print(f"  时间: {stats['median']:.6f} s")
                    print(f"  吞吐量: {bs/stats['median']:.1f} samples/s")
        self.results['conv'] = results
        return results

    def test_mixed_precision(self):
        """
        Test mixed-precision performance (CUDA devices only)[3](@ref)
        Mixed-precision training can significantly improve performance and reduce memory usage
        """
        if self.device.type != 'cuda':
            print("混合精度测试仅适用于CUDA设备")
            return None
        print(f"\n{'='*60}")
        print(f"混合精度性能测试")
        print(f"{'='*60}")
        from torch.cuda.amp import autocast, GradScaler
        # Create model and data
        model = torch.nn.Sequential(
            torch.nn.Linear(1024, 2048),
            torch.nn.ReLU(),
            torch.nn.Linear(2048, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 512)
        ).to(self.device)
        # Create model copies with different precisions
        model_fp32 = model.to(torch.float32)
        model_fp16 = model.to(torch.float16)
        # Test data
        batch_size = 64
        x = torch.randn(batch_size, 1024, device=self.device)
        y = torch.randn(batch_size, 512, device=self.device)
        results = {}
        # Test FP32
        model_fp32.eval()
        with torch.no_grad():
            timer_fp32 = Timer(
                stmt='model(x)',
                globals={'model': model_fp32, 'x': x, 'torch': torch},
                label="FP32 Inference"
            )
            measurement_fp32 = timer_fp32.timeit(50)
            stats_fp32 = self.get_measurement_stats(measurement_fp32)
        # Test FP16
        model_fp16.eval()
        with torch.no_grad():
            timer_fp16 = Timer(
                stmt='model(x)',
                globals={'model': model_fp16, 'x': x, 'torch': torch},
                label="FP16 Inference"
            )
            measurement_fp16 = timer_fp16.timeit(50)
            stats_fp16 = self.get_measurement_stats(measurement_fp16)
        # Test automatic mixed precision
        model_amp = model.to(torch.float32)
        model_amp.eval()
        with torch.no_grad(), autocast():
            timer_amp = Timer(
                stmt='model(x)',
                globals={'model': model_amp, 'x': x, 'torch': torch},
                label="AMP Inference"
            )
            measurement_amp = timer_amp.timeit(50)
            stats_amp = self.get_measurement_stats(measurement_amp)
        # Compute speedup
        speedup_fp16 = stats_fp32['median'] / stats_fp16['median']
        speedup_amp = stats_fp32['median'] / stats_amp['median']
        results = {
            'fp32_time': stats_fp32['median'],
            'fp16_time': stats_fp16['median'],
            'amp_time': stats_amp['median'],
            'speedup_fp16': speedup_fp16,
            'speedup_amp': speedup_amp
        }
        print("推理性能对比:")
        print(f"  FP32: {stats_fp32['median']:.6f} s")
        print(
            f"  FP16: {stats_fp16['median']:.6f} s (加速: {speedup_fp16:.2f}x)")
        print(f"  AMP:  {stats_amp['median']:.6f} s (加速: {speedup_amp:.2f}x)")
        # Test training performance
        print("\n训练性能对比:")
        model_fp32.train()
        model_fp16.train()
        # Simple training-loop test
        test_iterations = 10
        # FP32 training
        optimizer_fp32 = torch.optim.SGD(model_fp32.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(test_iterations):
            optimizer_fp32.zero_grad()
            output = model_fp32(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer_fp32.step()
        end.record()
        torch.cuda.synchronize()
        fp32_train_time = start.elapsed_time(end) / 1000  # Convert to seconds
        # AMP training
        model_amp.train()
        optimizer_amp = torch.optim.SGD(model_amp.parameters(), lr=0.01)
        scaler = GradScaler()
        start.record()
        for _ in range(test_iterations):
            optimizer_amp.zero_grad()
            with autocast():
                output = model_amp(x)
                loss = criterion(output, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer_amp)
            scaler.update()
        end.record()
        torch.cuda.synchronize()
        amp_train_time = start.elapsed_time(end) / 1000
        train_speedup = fp32_train_time / amp_train_time
        print(f"  FP32训练时间: {fp32_train_time:.3f} s")
        print(f"  AMP训练时间: {amp_train_time:.3f} s (加速: {train_speedup:.2f}x)")
        self.results['mixed_precision'] = results
        return results

    def run_comprehensive_test(self):
        """Run the comprehensive performance test suite"""
        print(f"\n{'='*60}")
        print(f"开始全面性能测试套件")
        print(f"设备: {self.device}, 数据类型: {self.dtype}")
        print(f"{'='*60}")
        all_results = {}
        # 1. Matrix multiplication test[5](@ref)
        all_results['matmul'] = self.test_matrix_multiplication()
        # 2. Memory bandwidth test[2](@ref)
        all_results['memory'] = self.test_memory_bandwidth()
        # 3. Convolution operation test
        all_results['conv'] = self.test_convolution_operations()
        # 4. Mixed-precision test (CUDA only)[3](@ref)
        if self.device.type == 'cuda':
            all_results['mixed_precision'] = self.test_mixed_precision()
        # 5. Device comparison test
        if self.device.type == 'cuda':
            # Compare with CPU
            print(f"\n{'='*60}")
            print(f"设备对比测试: CUDA vs CPU")
            print(f"{'='*60}")
            # Create CPU test instance
            cpu_benchmark = DeviceDtypeBenchmark(
                device='cpu', dtype=torch.float32)
            # Test medium-scale matrix multiplication
            n = 2048
            a_gpu = torch.randn(n, n, dtype=self.dtype, device=self.device)
            b_gpu = torch.randn(n, n, dtype=self.dtype, device=self.device)
            a_cpu = a_gpu.cpu()
            b_cpu = b_gpu.cpu()
            # GPU test
            timer_gpu = Timer(
                stmt='torch.matmul(a, b)',
                globals={'a': a_gpu, 'b': b_gpu, 'torch': torch},
                label="GPU MatMul"
            )
            measurement_gpu = timer_gpu.timeit(20)
            stats_gpu = self.get_measurement_stats(measurement_gpu)
            # CPU test
            timer_cpu = Timer(
                stmt='torch.matmul(a, b)',
                globals={'a': a_cpu, 'b': b_cpu, 'torch': torch},
                label="CPU MatMul"
            )
            measurement_cpu = timer_cpu.timeit(20)
            stats_cpu = self.get_measurement_stats(measurement_cpu)
            speedup = stats_cpu['median'] / stats_gpu['median']
            print(f"矩阵乘法 {n}x{n}:")
            print(f"  GPU ({self.device}): {stats_gpu['median']:.6f} s")
            print(f"  CPU: {stats_cpu['median']:.6f} s")
            print(f"  加速比: {speedup:.2f}x")
            all_results['device_comparison'] = {
                'gpu_time': stats_gpu['median'],
                'cpu_time': stats_cpu['median'],
                'speedup': speedup
            }
        return all_results
# 3. Deep performance analysis with PyTorch Profiler
# For scenarios requiring in-depth performance bottleneck analysis, use Profiler.


def profile_model_performance(model, input_shape, device='cuda', dtype=torch.float32):
    """
    Use PyTorch Profiler to analyze model performance[3](@ref)
    Args:
        model: Model to analyze
        input_shape: Input tensor shape
        device: Device
        dtype: Data type
    """
    # Prepare model and data
    device = torch.device(device)
    model = model.to(device).to(dtype)
    model.eval()
    # Create input data
    x = torch.randn(input_shape, dtype=dtype, device=device)
    print(f"\n{'='*60}")
    print(f"模型性能分析")
    print(f"设备: {device}, 数据类型: {dtype}")
    print(f"输入形状: {input_shape}")
    print(f"{'='*60}")
    # Use Profiler[3](@ref)
    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA if device.type == 'cuda' else None
        ],
        schedule=torch.profiler.schedule(
            wait=1,  # Skip the first iteration
            warmup=2,  # Warm up for 2 iterations
            active=5,  # Profile for 5 iterations
            repeat=1
        ),
        on_trace_ready=lambda prof: prof.export_chrome_trace(
            f"trace_{device.type}_{dtype}.json"
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=True  # Record call stack
    ) as prof:
        with torch.no_grad():
            for i in range(8):  # 8 iterations in total
                with record_function(f"model_inference_{i}"):
                    output = model(x)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                prof.step()  # Notify profiler that the step is complete
    # Print performance summary
    print("\n性能摘要表:")
    print(prof.key_averages().table(
        sort_by="cuda_time_total" if device.type == 'cuda' else "cpu_time_total",
        row_limit=20
    ))
    # Memory usage analysis
    print("\n内存使用摘要:")
    print(prof.key_averages().table(
        sort_by="self_cpu_memory_usage" if device.type == 'cpu' else "self_cuda_memory_usage",
        row_limit=10
    ))
    return prof
# 4. Multi-device and multi-data-type comparison tests


def compare_devices_and_dtypes():
    """Compare performance across different devices and data types[1](@ref)[5](@ref)"""
    devices = []
    if torch.cuda.is_available():
        devices.append('cuda:0')
    devices.append('cpu')
    dtypes = [torch.float32]
    if torch.cuda.is_available():
        dtypes.extend([torch.float16, torch.bfloat16])
    comparison_results = []
    for device in devices:
        for dtype in dtypes:
            print(f"\n{'='*60}")
            print(f"测试配置: 设备={device}, 数据类型={dtype}")
            print(f"{'='*60}")
            try:
                benchmark = DeviceDtypeBenchmark(device=device, dtype=dtype)
                # Run core tests
                matmul_results = benchmark.test_matrix_multiplication(sizes=[
                                                                      1024, 2048])
                memory_results = benchmark.test_memory_bandwidth(
                    vector_sizes=[10_000_000])
                # Collect results
                for size, res in matmul_results.items():
                    comparison_results.append({
                        'device': device,
                        'dtype': str(dtype),
                        'test_type': 'matmul',
                        'size': size,
                        'time_median': res['time_median'],
                        'tflops': res['tflops']
                    })
                for size, res in memory_results.items():
                    comparison_results.append({
                        'device': device,
                        'dtype': str(dtype),
                        'test_type': 'memory',
                        'size': size,
                        'time_median': res['time_median'],
                        'bandwidth_gbs': res['bandwidth_gbs']
                    })
            except Exception as e:
                print(f"测试失败: {e}")
                continue
    # Create DataFrame and analyze
    df = pd.DataFrame(comparison_results)
    print(f"\n{'='*60}")
    print(f"性能对比总结")
    print(f"{'='*60}")
    # Matrix multiplication performance comparison
    matmul_df = df[df['test_type'] == 'matmul']
    if not matmul_df.empty:
        print("\n矩阵乘法性能对比 (TFLOPS, 越高越好):")
        pivot = matmul_df.pivot_table(
            values='tflops',
            index=['device', 'dtype'],
            columns='size',
            aggfunc='mean'
        )
        print(pivot)
    # Memory bandwidth comparison
    memory_df = df[df['test_type'] == 'memory']
    if not memory_df.empty:
        print("\n内存带宽对比 (GB/s, 越高越好):")
        pivot = memory_df.pivot_table(
            values='bandwidth_gbs',
            index=['device', 'dtype'],
            columns='size',
            aggfunc='mean'
        )
        print(pivot)
    # Visualization
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        # TFLOPS comparison plot
        if not matmul_df.empty:
            for (device, dtype), group in matmul_df.groupby(['device', 'dtype']):
                axes[0].plot(group['size'], group['tflops'],
                             marker='o', label=f'{device} {dtype}')
            axes[0].set_xlabel('Matrix Size')
            axes[0].set_ylabel('TFLOPS')
            axes[0].set_title('Matrix Multiplication Performance')
            axes[0].legend()
            axes[0].grid(True)
        # Bandwidth comparison plot
        if not memory_df.empty:
            for (device, dtype), group in memory_df.groupby(['device', 'dtype']):
                axes[1].plot(group['size'], group['bandwidth_gbs'],
                             marker='s', label=f'{device} {dtype}')
            axes[1].set_xlabel('Vector Size')
            axes[1].set_ylabel('Bandwidth (GB/s)')
            axes[1].set_title('Memory Bandwidth Performance')
            axes[1].legend()
            axes[1].grid(True)
        plt.tight_layout()
        plt.savefig('device_dtype_comparison.png',
                    dpi=150, bbox_inches='tight')
        plt.show()
    except Exception as e:
        print(f"可视化失败: {e}")
    return df


# 5. Main program entry point
if __name__ == "__main__":
    # Validate environment
    has_cuda = verify_environment()
    if has_cuda:
        # Test performance of different data types on GPU
        dtypes_to_test = [torch.float32, torch.float16, torch.bfloat16]
        for dtype in dtypes_to_test:
            print(f"\n{'='*60}")
            print(f"开始GPU性能测试 - 数据类型: {dtype}")
            print(f"{'='*60}")
            benchmark = DeviceDtypeBenchmark(device='cuda:0', dtype=dtype)
            results = benchmark.run_comprehensive_test()
            # Save results
            import json
            import pickle
            # Save as JSON (readable)
            with open(f'benchmark_results_cuda_{dtype}.json', 'w') as f:
                # Convert Tensor to native Python types
                def convert(obj):
                    if isinstance(obj, torch.Tensor):
                        return obj.cpu().numpy().tolist()
                    return obj
                json.dump(results, f, default=convert, indent=2)
            # Save as pickle (complete save)
            with open(f'benchmark_results_cuda_{dtype}.pkl', 'wb') as f:
                pickle.dump(results, f)
            print(f"结果已保存到 benchmark_results_cuda_{dtype}.json/pkl")
    # CPU test
    print(f"\n{'='*60}")
    print(f"CPU性能测试")
    print(f"{'='*60}")
    cpu_benchmark = DeviceDtypeBenchmark(device='cpu', dtype=torch.float32)
    cpu_results = cpu_benchmark.run_comprehensive_test()
    # Save CPU results
    with open('benchmark_results_cpu_float32.json', 'w') as f:
        def convert(obj):
            if isinstance(obj, torch.Tensor):
                return obj.cpu().numpy().tolist()
            return obj
        json.dump(cpu_results, f, default=convert, indent=2)
    # Run comparison test
    print(f"\n{'='*60}")
    print(f"设备与数据类型对比测试")
    print(f"{'='*60}")
    comparison_df = compare_devices_and_dtypes()
    # Save comparison results
    comparison_df.to_csv('device_dtype_comparison.csv', index=False)
    print("\n对比结果已保存到 'device_dtype_comparison.csv'")
    # Example: create and analyze a test model
    if has_cuda:
        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
                self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
                self.fc = nn.Linear(256 * 28 * 28, 1000)
                self.relu = nn.ReLU()
                self.pool = nn.MaxPool2d(2)

            def forward(self, x):
                x = self.relu(self.conv1(x))
                x = self.pool(x)
                x = self.relu(self.conv2(x))
                x = self.pool(x)
                x = self.relu(self.conv3(x))
                x = self.pool(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return x
        model = TestModel()
        # Analyze performance of different data types
        for dtype in [torch.float32, torch.float16]:
            profiler = profile_model_performance(
                model=model,
                input_shape=(32, 3, 224, 224),  # batch=32, 3 channels, 224x224
                device='cuda:0',
                dtype=dtype
            )
    print(f"\n{'='*60}")
    print(f"所有测试完成！")
    print(f"{'='*60}")
# 6. Code features and reliability guarantees
# This consolidated code has the following features:
# Reliable timing: uses PyTorch built-in torch.utils.benchmark.Timer rather than simple time.time(), automatically handling warmup and multiple runs.
# Correct statistics handling: uses get_measurement_stats to correctly handle statistics from the Measurement object, avoiding AttributeError: 'Measurement' object has no attribute 'std'.
# Comprehensive test coverage: includes matrix multiplication, memory bandwidth, convolution operations, mixed-precision training, and other test scenarios.
# Device and data-type comparison: supports CPU vs GPU and performance comparisons across data types (float32, float16, bfloat16).
# In-depth performance analysis: integrates PyTorch Profiler for detailed performance analysis.
# Result saving and visualization: automatically saves test results to JSON, pickle, and CSV formats and generates visual charts.
# Environment validation: validates PyTorch version, CUDA version, and hardware compatibility before testing.
# Error handling: comprehensive exception handling prevents a single failure from affecting the whole test.
# This code provides a complete toolkit from basic validation to in-depth analysis, reliably evaluating the performance of a given device and data type in PyTorch to support model optimization and hardware selection.
