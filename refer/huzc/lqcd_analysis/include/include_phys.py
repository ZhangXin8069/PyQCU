def gamma(n:int):
    import numpy
    assert isinstance(n,int)  
    def multiply_matrices(*matrices):
        if len(matrices) < 2:
            raise ValueError("need 2 matrixs at least")

        result = matrices[0]

        for matrix in matrices[1:]:
            result = numpy.dot(result, matrix)

        return result


    g1 =numpy.array(
            [
                [0, 0, 0, 1j],
                [0, 0, 1j, 0],
                [0, -1j, 0, 0],
                [-1j, 0, 0, 0],
            ]
    )
    g2 =numpy.array(
            [
                [0, 0, 0, -1],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [-1, 0, 0, 0],
            ]
        )
    g3 =numpy.array(
            [
                [0, 0, 1j, 0],
                [0, 0, 0, -1j],
                [-1j, 0, 0, 0],
                [0, 1j, 0, 0],
            ]
        )
    g4 =numpy.array(
            [
                [0, 0, 1, 0],
                [0, 0, 0, 1],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ]
        )
    c4 = int(n/8)
    n = n%8
    c3 = int(n/4)
    n = n%4
    c2= int(n/2)
    n = n%2
    c1 = n
    mat = [ 0,0,0,0 ]
    mat[0] = g1 if c1==1 else numpy.eye(4)
    mat[1] = g2 if c2==1 else numpy.eye(4)
    mat[2] = g3 if c3==1 else numpy.eye(4)
    mat[3] = g4 if c4==1 else numpy.eye(4)
    return multiply_matrices(mat[0],mat[1],mat[2],mat[3])
def main():
    print(gamma(8))
if __name__ == '__main__':
        main()


