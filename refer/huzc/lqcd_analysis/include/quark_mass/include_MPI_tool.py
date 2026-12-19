import numpy as np
def MPI_task_distribution(num_task,size):           ## size=mpisize
    if (num_task <= size):
        loc_task=['none']*size
        for c in range(size):
            if (c<num_task):
                loc_task[c] = [c]
    else:
        n1 = num_task/size                          #number of tasks for per cpu
        n2 = int(num_task/size)                     #number of tasks for per cpu la least
        residual = num_task%size
        if (residual==0):
            loc_task = [np.array( range(int(c*n1),int((c+1)*n1)) ) for c in range(size)]
        else:
            loc_task=[]
            start = 0
            for rank in range(size):
                if (rank<residual):
                    end = start+n2+1
                else:
                    end = start+n2
                loc_task.append(np.array(range(start,end)))
                start = end
    return loc_task