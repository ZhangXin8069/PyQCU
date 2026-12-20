from mpi4py import MPI

def parallel_function(rank):
    # Your parallel code here
    result = rank * 2
    return result

if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Distribute tasks
    local_result = parallel_function(rank)

    # Gather results
    results = comm.gather(local_result, root=0)
    print(rank,results)
    if rank == 0:
        final_result = sum(results)
        print("Final result:", final_result)
