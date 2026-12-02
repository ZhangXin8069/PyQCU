"""GPU MRHS inversion + independent CPU contraction; physical inputs are fixed.

Launch using the adjacent .async.sh script. MPI/CUDA initialization is inside
main() because spawn imports this file again in the CPU-only child process.
"""
from contextlib import ExitStack
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import sys
from time import perf_counter
import traceback
from uuid import uuid4


# ---------------- Fixed inputs, corresponding to the original program ----------------
grid_size = [1, 1, 1, 16]
latt_size = [64, 64, 64, 128]
Ne, Ns, Nc = 300, 4, 3
source_range = range(300)
t_list = range(0, 128, 1)
project_path = "/public/home/sush/EasyDistillation"
resource_path = project_path + "/work/resource/beta6.41_mu-0.2334_ms-0.2030_L64x128/H20"
file_path = (
    "/public/home/sunp/sunpeng_public/HMC_2026_01_09/"
    "hmc_tune_sunpeng_v3_fix_mass_2334_2030_b6.41_u0_64_128/"
    "beta6.41_mu-0.2334_ms-0.2030_L64x128_cfg_"
)
eigen_path = "/public/group/lqcd/sush/eigenvectors/beta6.41_mu-0.2334_ms-0.2030_L64x128"
out_prefix = "/nexdata/project/lqcd/sush/perambulators/beta6.41_mu-0.2334_ms-0.2030_L64x128"
# out_prefix = "/public/home/sush/EasyDistillation/work/new/perambulators"
eigen_name = "e300_stout_smear_10_0.12"


def new_shared_array(shape):
    import numpy as np
    memory = shared_memory.SharedMemory(create=True, size=math.prod(shape) * 16)
    try:
        array = np.ndarray(shape, dtype="<c16", buffer=memory.buf)
    except BaseException:
        memory.unlink()
        memory.close()
        raise
    return memory, array


def attach_shared_array(description):
    import numpy as np
    name, shape = description
    memory = shared_memory.SharedMemory(name=name)
    return memory, np.ndarray(shape, dtype="<c16", buffer=memory.buf)


def save_perambulator(path, data):
    import numpy as np
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    stream = temporary.open("xb")
    try:
        with stream:
            np.save(stream, data, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cpu_contraction(eigen_description, slot_descriptions, output_description,
                    tasks, free_slots, messages, cpu_cores, rank):
    """CPU-only child: no CuPy, PyQUDA or MPI imports in this function."""
    os.sched_setaffinity(0, cpu_cores)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "7"
    memories = []
    try:
        import numpy as np
        # Verify NumPy complex matrix multiplication before acknowledging startup.
        np.matmul(np.eye(1, dtype=np.complex128), np.eye(1, dtype=np.complex128))
        memory, eigen_dagger = attach_shared_array(eigen_description)
        memories.append(memory)
        eigen_dagger.flags.writeable = False
        slots = []
        for description in slot_descriptions:
            memory, array = attach_shared_array(description)
            memories.append(memory)
            slots.append(array)
        memory, output = attach_shared_array(output_description)
        memories.append(memory)
        messages.put(("ready",))
        while True:
            task = tasks.get()
            if task is None:
                break
            if task[0] == "finish_time":
                messages.put(("finished", task[1]))
                continue
            _, slot, source_t, source_index, eigen_index = task
            start = perf_counter()
            sv = slots[slot]  # [e,t,z,y,x/2,i,j,a], read-only until done.
            for t in range(eigen_dagger.shape[0]):
                # q=(e,z,y,x/2,a): A[k,q] B[q,(i,j)]. A is ALREADY conjugated.
                a = eigen_dagger[t].reshape(eigen_dagger.shape[1], -1)
                b = np.asfortranarray(
                    sv[:, t].transpose(0, 1, 2, 3, 6, 4, 5).reshape(-1, 16)
                )
                c = np.matmul(a, b)  # A is already conjugated; no extra conjugation.
                output[t, :, :, :, source_index] = c.reshape(-1, 4, 4).transpose(1, 2, 0)
            contraction_time = perf_counter() - start
            messages.put(("contracted", source_t, source_index, eigen_index, contraction_time))
            # Ownership is returned ONLY after every read of this slot is complete.
            free_slots.put(slot)
        messages.put(("stopped",))
    except BaseException:
        messages.put(("error", traceback.format_exc()))
        raise
    finally:
        for memory in memories:
            memory.close()  # The parent owns unlink().


class PerambulatorGenerator:
    def __init__(self):
        import cupy as cp
        from mpi4py import MPI
        from pyquda_utils import core
        from pyquda import enum_quda

        self.latt_info = core.LatticeInfo(latt_size, t_boundary=-1, anisotropy=1.0)
        self.source_range = source_range
        self.dirac = core.getDirac(
            self.latt_info, -0.2334, 1e-9, 10000, 1.0,
            1.140825606017, 1.140825606017, [[8, 8, 4, 2], [4, 4, 8, 2]],
        )
        self.dirac.invert_param.verbosity = enum_quda.QudaVerbosity.QUDA_SUMMARIZE
        self.dirac.multigrid.param.setup_use_mma = [0] * 5
        self.dirac.multigrid.param.dslash_use_mma = [0] * 5
        self.rank = core.getMPIRank()
        self.cores = sorted(os.sched_getaffinity(0))
        if len(self.cores) < 8:
            raise RuntimeError("This script needs 8 CPU cores per MPI rank.")
        lx, ly, lz, lt = self.latt_info.size
        self.memories = []
        self.shared_names_linked = True
        self.registered = []
        self.worker = None
        self.gauge_loaded = False
        self.queues = []
        self.timings = {}

        # Two host result slots permit CPU contraction while the GPU advances.
        eigen_shape = (lt, Ne, 2, lz, ly, lx // 2, Nc)
        sv_shape = (2, lt, lz, ly, lx // 2, Ns, Ns, Nc)
        output_shape = (lt, Ns, Ns, Ne, len(self.source_range))
        needed = 16 * (math.prod(eigen_shape) + 2 * math.prod(sv_shape) + math.prod(output_shape))
        local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
        node_needed = local_comm.reduce(needed, op=MPI.SUM, root=0)
        shm_error = None
        if local_comm.rank == 0:
            hostname = MPI.Get_processor_name()
            try:
                fs = os.statvfs("/dev/shm")
                available = fs.f_bavail * fs.f_frsize
                if node_needed > available:
                    gib = 1024**3
                    shm_error = (
                        f"{hostname}: /dev/shm needs {node_needed / gib:.2f} GiB, "
                        f"only {available / gib:.2f} GiB available"
                    )
            except OSError as exc:
                shm_error = f"{hostname}: cannot check /dev/shm: {exc}"
        local_comm.Free()
        shm_errors = [error for error in MPI.COMM_WORLD.allgather(shm_error) if error]
        if shm_errors:
            raise MemoryError("\n".join(shm_errors))
        try:
            self.eigen_memory, self.eigen_dagger = self.allocate(eigen_shape)
            self.slots = [self.allocate(sv_shape) for _ in range(2)]
            self.output_memory, self.output = self.allocate(output_shape)
            self._SV = cp.empty(sv_shape, dtype="<c16")
        except BaseException:
            self.close()
            raise

    def allocate(self, shape):
        memory, array = new_shared_array(shape)
        self.memories.append(memory)
        return memory, array

    def stout_smear(self, nstep, rho, dir_ignore=3):
        self.gauge_field_smear.stoutSmear(nstep, rho, dir_ignore)

    def start_cpu(self):
        import cupy as cp
        ctx = mp.get_context("spawn")  # Never fork an initialized MPI/CUDA rank.
        self.tasks = ctx.SimpleQueue()  # Direct delivery; no Python feeder thread.
        self.free_slots = ctx.Queue()
        self.messages = ctx.Queue()
        self.queues = [self.tasks, self.free_slots, self.messages]
        for slot in range(2):
            self.free_slots.put(slot)
        describe = lambda memory, array: (memory.name, array.shape)
        self.worker = ctx.Process(
            target=cpu_contraction,
            args=(describe(self.eigen_memory, self.eigen_dagger),
                  [describe(*slot) for slot in self.slots],
                  describe(self.output_memory, self.output), self.tasks,
                  self.free_slots, self.messages, self.cores[1:8], self.rank),
        )
        self.worker.start()
        self.wait_cpu("ready")
        # Both processes have mapped the arrays. Remove the names so a forced
        # job exit releases the pages as soon as those mappings are gone.
        self.unlink_shared_arrays()
        os.sched_setaffinity(0, self.cores[:1])
        self.eigen_dagger.flags.writeable = False
        try:
            for _, array in self.slots:
                cp.cuda.runtime.hostRegister(array.ctypes.data, array.nbytes, 0)
                self.registered.append(array.ctypes.data)
        except cp.cuda.runtime.CUDARuntimeError:
            for pointer in self.registered:
                cp.cuda.runtime.hostUnregister(pointer)
            self.registered.clear()
            print(f"rank={self.rank}: hostRegister failed; using synchronous D2H.", flush=True)

    def check_cpu(self):
        if self.worker.exitcode is not None:
            raise RuntimeError(f"CPU contraction worker exited: {self.worker.exitcode}")

    def log_cpu_result(self, message):
        if message[0] == "error":
            raise RuntimeError(message[1])
        if message[0] != "contracted":
            return False
        _, source_t, source_index, eigen, cpu_time = message
        invert_time, copy_time, wait_time, used, free, total = self.timings.pop((source_t, source_index))
        print(f"rank={self.rank}, t_source={source_t}, Ne = {eigen}: "
              f"GPU inv t = {invert_time:.4f} sec, CPU contraction t = {cpu_time:.4f} sec, "
              f"device mem: {used:.3f} GiB, free: {free:.3f} GiB, total: {total:.3f} GiB, "
              f"D2H = {copy_time:.4f} sec, buffer wait = {wait_time:.6f} sec.", flush=True)
        return True

    def collect_cpu_logs(self):
        # Logging never waits for a contraction; QUDA may continue immediately.
        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                return
            if not self.log_cpu_result(message):
                raise RuntimeError(f"Unexpected CPU worker message: {message}")

    def wait_cpu(self, kind, source_t=None):
        while True:
            try:
                message = self.messages.get(timeout=0.2)
            except queue.Empty:
                self.check_cpu()
                continue
            if self.log_cpu_result(message):
                continue
            if message[0] != kind or (source_t is not None and message[1] != source_t):
                raise RuntimeError(f"Unexpected CPU worker message: {message}")
            return

    def calc(self, t):
        import cupy as cp
        from pyquda_utils import core
        if self.worker is None:
            self.start_cpu()
        if not self.gauge_loaded:
            self.dirac.loadGauge(self.gauge_field_smear)
            self.gauge_loaded = True
        lx, ly, lz, lt = self.latt_info.size
        gt = self.latt_info.grid_coord[3]
        for source_index, eigen in enumerate(self.source_range):
            self.collect_cpu_logs()
            start = perf_counter()
            # Exactly the original four-spin MRHS source and inversion.
            v = core.MultiLatticeFermion(self.latt_info, Ns)
            v.data[...] = 0
            if gt * lt <= t < (gt + 1) * lt:
                vector = cp.asarray(self.eigen_dagger[t % lt, eigen].conj())
                for spin in range(Ns):
                    data = v[spin].data.reshape(2, lt, lz, ly, lx // 2, Ns, Nc)
                    data[:, t % lt, :, :, :, spin, :] = vector
                del vector
            solution = self.dirac.invertMultiSrc(v)
            cp.cuda.runtime.deviceSynchronize()
            invert_time = perf_counter() - start
            wait_start = perf_counter()
            while True:
                self.check_cpu()
                try:
                    slot = self.free_slots.get(timeout=0.2)
                    break
                except queue.Empty:
                    self.collect_cpu_logs()
            wait_time = perf_counter() - wait_start
            for spin in range(Ns):
                self._SV.reshape(-1, Ns, Ns, Nc)[:, :, spin, :] = solution[spin].data.reshape(-1, Ns, Nc)
            del solution, v
            copy_start = perf_counter()
            # Wait for the COPY, then deliver the slot directly. Do NOT wait for
            # CPU contraction: the next loop iteration starts the next inversion.
            self._SV.get(out=self.slots[slot][1], blocking=True)
            copy_time = perf_counter() - copy_start
            # Device-wide usage after this source's inversion/copy, including
            # QUDA and CuPy memory pools. Store it with this exact source index.
            free, total = cp.cuda.runtime.memGetInfo()
            self.timings[(t, source_index)] = (
                invert_time, copy_time, wait_time,
                (total-free)/1024**3, free/1024**3, total/1024**3,
            )
            self.tasks.put(("contract", slot, t, source_index, eigen))
            self.collect_cpu_logs()
        # FIFO marker: all sources for this time must finish BEFORE MPI gather.
        self.tasks.put(("finish_time", t))
        self.wait_cpu("finished", t)
        if self.timings:
            raise RuntimeError("Missing CPU timing messages at end of source time.")
        return self.output

    def unlink_shared_arrays(self):
        if self.shared_names_linked:
            for memory in self.memories:
                try:
                    memory.unlink()
                except FileNotFoundError:
                    pass
            self.shared_names_linked = False

    def close(self):
        # ExitStack attempts the remaining releases even if a cleanup step fails.
        with ExitStack() as cleanup:
            cleanup.callback(os.sched_setaffinity, 0, self.cores)
            for memory in self.memories:
                cleanup.callback(memory.close)
            cleanup.callback(self.unlink_shared_arrays)
            if self.registered:
                import cupy as cp
                for pointer in self.registered:
                    cleanup.callback(cp.cuda.runtime.hostUnregister, pointer)
            for q in self.queues:
                cleanup.callback(q.close)
                if hasattr(q, "cancel_join_thread"):
                    cleanup.callback(q.cancel_join_thread)
            if self.worker is not None and self.worker.pid is not None:
                try:
                    if self.worker.is_alive():
                        self.tasks.put(None)
                        self.worker.join(timeout=10)
                finally:
                    if self.worker.is_alive():
                        self.worker.terminate()
                        self.worker.join(timeout=10)
                        if self.worker.is_alive():
                            self.worker.kill()
                    self.worker.join()


def load_compress(self, key):
    """Read the same files; keep the full conjugated eigenbasis in CPU memory."""
    import numpy as np
    from pyquda_utils import io
    self.gauge_field_smear = io.readQIOGauge(f"{file_path}{key}.lime")
    lx, ly, lz, lt = self.latt_info.size
    gt = self.latt_info.grid_coord[3]
    for local_t in range(lt):
        global_t = gt * lt + local_t
        array = np.load(f"{eigen_path}/{key}/{key}_t{global_t:03d}_{eigen_name}.npy", allow_pickle=False)
        if array.shape != (Ne, lz, ly, lx, Nc) or array.dtype != np.dtype("<c16"):
            raise ValueError(f"Unexpected eigenvector shape/dtype at t={global_t}: {array.shape}, {array.dtype}")
        for z in (0, 1):
            for y in (0, 1):
                p = (local_t + z + y) % 2
                np.conjugate(array[:, z::2, y::2, p::2],
                             out=self.eigen_dagger[local_t, :, 0, z::2, y::2])
                np.conjugate(array[:, z::2, y::2, 1-p::2],
                             out=self.eigen_dagger[local_t, :, 1, z::2, y::2])
        del array
        print(f"LOAD rank={self.rank} t={global_t}", flush=True)


def main():
    # Only the configuration changes between Slurm array tasks.
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise ValueError("Usage: python perambulator....async.py CONFIG_ID")
    conf_id = str(int(sys.argv[1]))
    
    conf_id_dict = {}
    conf_id_dict['2340'] = [x for x in range(128)]
    conf_id_dict['2460'] = [x for x in range(62, 128, 1)]
    conf_id_dict['2700'] = [x for x in range(128)]
    
    conf_id_dict['2780'] = [127]
    conf_id_dict['2800'] = [78, 127]
    conf_id_dict['2820'] = [56, 127]
    conf_id_dict['2840'] = [60, 127]
    conf_id_dict['2860'] = [127]
    conf_id_dict['2880'] = [127]
    conf_id_dict['2900'] = [127]
    conf_id_dict['2920'] = [127]
    conf_id_dict['2940'] = [127]
    conf_id_dict['2980'] = [127]
    conf_id_dict['3020'] = [127]
    conf_id_dict['3040'] = [x for x in {66, 128, 1}]
    conf_id_dict['3060'] = [x for x in {92, 128, 1}]
    conf_id_dict['3080'] = [x for x in {71, 128, 1}]
    

    
    if conf_id in conf_id_dict.keys():
        t_list = conf_id_dict[conf_id]
        
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from mpi4py import MPI
    import pyquda
    from packaging.version import Version
    if MPI.COMM_WORLD.size != 16:
        raise ValueError("Launch exactly 16 MPI ranks on two 8-GPU nodes.")
    # Initialize directly: importing lattice also pulls in unrelated SymPy APIs.
    pyquda.init(grid_size, backend="cupy", resource_path=resource_path)
    if Version(pyquda.__version__) < Version("0.9.0"):
        raise RuntimeError(f"PyQUDA {pyquda.__version__} < required 0.9.0")
    if MPI.COMM_WORLD.rank == 0:
        print(f"PyQUDA installed in: {pyquda.__file__}", flush=True)
    from pyquda_utils.core import gatherLattice, getMPIRank
    PerambulatorGenerator.load_compress = load_compress
    destination = Path(out_prefix) / "light" / conf_id
    if getMPIRank() == 0:
        destination.mkdir(parents=True, exist_ok=True)
    MPI.COMM_WORLD.Barrier()

    # Same order as the original: create -> load -> smear -> calc -> gather -> save.
    perambulator = PerambulatorGenerator()
    try:
        perambulator.load_compress(conf_id)
        perambulator.stout_smear(1, 0.125, 4)
        for t in t_list:
            peramb = perambulator.calc(t)
            peramb_h = gatherLattice(peramb, axes=[0, -1, -1, -1], reduce_op="sum", root=0)
            if getMPIRank() == 0:
                path = destination / f"t{t:03d}_{eigen_name}.npy"
                save_perambulator(path, peramb_h)
                print(f"SAVED {path} shape={peramb_h.shape}", flush=True)
        # Other ranks must wait until rank 0 has written the final result.
        MPI.COMM_WORLD.Barrier()
        if perambulator.gauge_loaded:
            perambulator.dirac.freeGauge()
    finally:
        perambulator.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        if "mpi4py.MPI" in sys.modules:
            sys.modules["mpi4py.MPI"].COMM_WORLD.Abort(1)
        raise
