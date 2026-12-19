from mpi4py import MPI
import multiprocessing

def parallel_function(rank, shared_variable):
    shared_variable.value = rank
    result = shared_variable.value
    print(f"Process {rank}: Shared variable value is {result}")

if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # 创建共享变量
    shared_variable = multiprocessing.Value("i", 0)

    # 在共享变量中存储数据
    shared_variable.value = 0

    # 启动并行函数
    parallel_function(rank, shared_variable)

    # 等待所有进程完成
    comm.Barrier()

    if rank == 0:
        print("All processes have completed their work.")

    print(rank,shared_variable.value)

