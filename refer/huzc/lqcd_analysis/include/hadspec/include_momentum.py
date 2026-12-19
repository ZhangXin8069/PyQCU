def get_pmodes(Q2:int):
    """
        pmod[ne]=[pz,py,pz] 
    """
    import numpy 
    max_value = int(Q2**0.5) + 1
    pmodes = []

    inp=0
    for x in range(-max_value - 1, max_value + 1):
        for y in range(-max_value - 1, max_value + 1):
            for z in range(-max_value - 1, max_value + 1):
                p_squared = x**2 + y**2 + z**2
                if p_squared == Q2:
                    pmodes.append([ x, y, z])
                    inp = inp + 1
    
    return pmodes