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
    #         # Create a thread and start it
    #         thread = threading.Thread(target=worker_function)
    #         thread.start()

    #         # Main thread sleeps for a while
    #         time.sleep(5)

    #         # Stop the thread
    #         thread._stop()
    #     elif rank == 1:
    #         # Another process can continue executing other tasks
    #         print("Process 1 is active.")

    comm.Barrier()

