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

    # Create shared variable
    shared_variable = multiprocessing.Value("i", 0)

    # Store data in the shared variable
    shared_variable.value = 0

    # Start the parallel function
    parallel_function(rank, shared_variable)

    # Wait for all processes to finish
    comm.Barrier()

    if rank == 0:
        print("All processes have completed their work.")

    print(rank,shared_variable.value)

