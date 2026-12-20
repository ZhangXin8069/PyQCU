from mpi4py import MPI
import threading
import time

def worker_function():
    while True:
        print("Thread is active.")
        time.sleep(1)

if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
     
    thread = threading.Thread(target=worker_function)
    thread.start()
    if rank !=0:
        thread._stop()
    print("huzhch",rank)
    
    print("ok,now")
     
    if rank !=0:
        thread.start()
    print(rank)
    # if size != 2:
    #     print("This example requires exactly 2 MPI processes.")
    # else:
    #     if rank == 0:
    #         # 创建一个线程并启动它
    #         thread = threading.Thread(target=worker_function)
    #         thread.start()

    #         # 主线程休眠一段时间
    #         time.sleep(5)

    #         # 停止线程
    #         thread._stop()
    #     elif rank == 1:
    #         # 另一个进程可以继续执行其他任务
    #         print("Process 1 is active.")

    comm.Barrier()

