import include
from include.include_phys import gamma
import os 
import re
from collections import Counter
from opt_einsum import contract
import numpy as np
import cupy
from time import time as timer,time 
# from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np

class Contract_BLD:
    def __init__(self,nodes:list=[],NexList:list=[],Nex=0):
        self.operator    = {}
        self.all_indices = set()

        assert len(nodes) == len(NexList)
        self.NexList = NexList
        self.nodes   = nodes
        self.flavour = ['u','d','s','c']
        self.peram_lib ={ 
            "u":{   },
            "d":{   },
            "s":{   },
            "c":{   },
        }
        self.quarks = {}
        self.dirac_contract = {}
        pass

    def add_operator(self, name, tensor, str_ope, t, dtype=None):
        """
        Add a tensor to the network
        
        Args:
            name: Tensor variable name (e.g., 'vvv', 'aa')
            tensor: numpy array
            indices: List of index labels (e.g., [1,2,3])
        
        Raises:
            ValueError: If tensor ndim doesn't match indices length or indices are already used
        """

        # Keep operator data on the selected backend (CuPy/Numpy) from the
        # moment it enters the contraction network.  This avoids repeating
        # host-to-device transfers for every Feynman branch.
        if dtype is not None and isinstance(tensor, np.ndarray):
            tensor = tensor.astype(dtype, copy=False)
        tensor = include.get_backend().asarray(tensor, dtype=dtype)
        if name in self.operator.keys(): 
            quarks,flvs = extract_quark_info(str_ope)
            self.operator[name] ={ 'tensor': tensor, 'indice': flvs, 'quarks': quarks}
        else:
            quarks,flvs = extract_quark_info(str_ope)
            # print(quarks)
            # print(flvs)
            if len(flvs) != tensor.ndim: raise ValueError(f"Tensor '{name}' has ndim {tensor.ndim} but got {len(flvs)} indices")
        
            duplicate_indices = set(flvs) & self.all_indices
            if duplicate_indices: raise ValueError(f"Indices {duplicate_indices} already used by other tensors")
        
            self.operator[name] ={ 'tensor': tensor, 'indice': flvs, 'quarks': quarks}
            self.all_indices.update(flvs)
            ii = -1
            for flv in flvs:
                ii += 1
                if flv in  self.quarks.keys():  raise ValueError(f"{flv},quark field indece is repetition.")
                else:      self.quarks[flv] = {"q": quarks[ii],'t':t}
        return 0

    def add_dirac_contract(self,Diquark:list, gamma):
        index = len(self.dirac_contract.keys())
        self.dirac_contract.update({  index: {'DiQuark': Diquark, 'gammaMatrix': gamma }})
        return 0

    def add_perambulator(self, peram, flv, t=[0,0], dtype=None):
        """
        Add a perambulator to the network
        
        Args:
            peram: perambulator, numpy array (4,4,Nex,Nex)
            name: tag ([u,s,d,c] )
            indices: 
        
        Raises:
            ValueError: If tensor ndim doesn't match indices length or indices are already used
        """
        # quarks,labels = extract_quark_info(str_ope)
        # print(quarks)
        # Upload each perambulator once when using the GPU backend.  The
        # derived anti-perambulator below then stays on the same device.
        if dtype is not None and isinstance(peram, np.ndarray):
            peram = peram.astype(dtype, copy=False)
        peram = include.get_backend().asarray(peram, dtype=dtype)
        [Id2,Id1,Ne2,Ne1] = peram.shape
        assert len(t) == 2

        # assert ((Ne1 == self.Nex)  and (Ne1 == self.Nex) and  (Id1==4) and (Id2==4))
        assert ( (Id1==4) and (Id2==4) )
        # print([Id2,Id1,Ne2,Ne1])
        assert (flv in self.flavour)

        g15         = include.get_backend().asarray(gamma(15), dtype=dtype)
        # peram_dir = {'+':peram, "-":anti_peram,'t':t}
        tag   = f"{t[1]}<<---{t[0]}"
        self.peram_lib[flv].update({tag: peram})
        if t[0] != t[1]: 
            anti_peram = contract( "ab,cblm,cd->adml",g15, peram.conj(),g15)
            tag   = f"{t[0]}<<---{t[1]}"
            self.peram_lib[flv].update({tag: anti_peram})
        # self.peram_lib[tag][index]  = peram_dir
        return 0

    def add_perambulator_auto(self,func_get_data,flv:str,tList:list,dtype=None):
        assert len(tList) == len(self.nodes)
        assert (flv in self.flavour)


        for i in range(len(self.nodes)):
            tsrc    = tList[i]
            Nex_src = self.NexList[i]
            for j in range(len(self.nodes)):
                if (i<=j):
                    tsnk    = tList[j]
                    Nex_snk = self.NexList[j]
                    peram = func_get_data(tsrc,tsnk)[...,:Nex_snk,:Nex_src]
                    self.add_perambulator(peram=peram,flv=flv,t=[ self.nodes[i],self.nodes[j] ],dtype=dtype)
                else: pass
        return 0



    def get_peram(self, q:int, Aq:int):
        #  contracion   < q Aq >  
        quark1  =  self.quarks[Aq]     #?  quark1 = {"q": quarks[ii],'t':t}
        quark2  =  self.quarks[q]     
        prm_tag =  f"{quark2['t']}<<---{quark1['t']}"
        flv_tag =  quark2['q']
        # print(prm_tag )
        # print(self.peram_lib[flv_tag][prm_tag].shape)
        # print(quark1,quark2)
        assert flv_tag in self.flavour
        # print(flv_tag,':',prm_tag)
        return  self.peram_lib[flv_tag][prm_tag]

    def list_operators(self):
        """Display all registered operators with their shapes and indices"""
        for name, data in self.operator.items():
            print(f"Operator: {name}, Shape: {data['tensor'].shape}, Indices: {data['indice']}")
        return len(self.operator)                       # Optional: return count of operators
    
    
    def check_operator(self):
        for k in list(self.operator.keys()): print("name:",k, ". data shape:", self.operator[k]['tensor'].shape, ".  indice:", self.operator[k]['indice'])
        return 0

    def check_peram(self):
        for flv in self.flavour:         
            for k in list(self.peram_lib[flv].keys()):
                print( k,  ':ndarray shape = ', self.peram_lib[flv][k].shape )
        return 0


    # def contract_by_indices(self, index_sequence,memory=16):
    #     """
    #     Contract tensors based on an index sequence
        
    #     Args:
    #         index_sequence: List of indices specifying which tensors to contract
    #                        (e.g., [1,2,4,5,6] for contracting vv[1,2] and vvv[4,5,6])
        
    #     Returns:
    #         Contracted tensor
        
    #     Raises:
    #         ValueError: If the index sequence doesn't match stored tensors
    #     """
    #     # Find which tensors contain these indices
    #     # comm,mpisize,rank = MPI_init(1)
    #     backend = include.get_backend()
    #     # print(backend)
    #     # if rank==0:print(index_sequence)

    #     if len(index_sequence) != len(set(index_sequence)): raise ValueError("There are repetitive quark" )

    #     involved_tensors = []
    #     involved_indices = []
    #     involved_opetors = []
    #     contract_index   = ""

    #     #! weave operators:
    #     for name_o, data in self.operator.items():
    #         indice  =  data['indice']
    #         exis_label = np.asarray(indice) * 0
            
    #         ii = -1
    #         for ind in indice:
    #             ii = ii + 1 
    #             if ind in index_sequence: exis_label[ii] = 1
    #             exis_label[ii] = 1  if ind in index_sequence else 0
    #         if ( exis_label.all() != (exis_label[0] * np.ones_like(exis_label[0])).all() ): raise ValueError("Error:Operator is not complete.")
    #         elif  (exis_label[0]==1): 
    #             involved_opetors.append(name_o)
    #             involved_tensors.append(backend.asarray(data['tensor']))
    #             involved_indices.append(data['indice']) 
    #         else:  pass
    #     # if set(involved_indices) != set(index_sequence) : raise ValueError("Some index is wrong") 
            
    #     # print(involved_indices,involved_opetors)
    #     # for data in involved_tensors:  print(data.shape)
    #     # contract_index = convert_numbers_to_letters(involved_indices)
    #     contract_index = convert_numbers_to_flavour(involved_indices)
    #     # print(contract_index)
    #     contract_index += ","

    #     #!  weave perambulator:
    #     for i in range(len(index_sequence)//2):
    #         j = 2*i
    #         q     =  index_sequence[j]
    #         Aq    =  index_sequence[j+1]
    #         peram =  self.get_peram(q=q,Aq=Aq)  #(q,Aq)
    #         involved_tensors.append(backend.asarray(peram))
    #         # contract_index +=  numbers_to_letters_peram([q,Aq]) 
    #         contract_index +=  numbers_to_letters_peram_Elliott([q,Aq]) 
    #         contract_index += ","
    #     #!  weave dirac matrix:
    #     for i in range(len(self.dirac_contract.keys())):
    #         # if rank==0:print(self.dirac_contract[i])
    #         [flv1,flv2] = self.dirac_contract[i]['DiQuark']
    #         b1 = (flv1 in index_sequence)
    #         b2 = (flv2 in index_sequence)
    #         if b1 != b2 : raise  ValueError
    #         elif b1:
    #             involved_tensors.append(backend.asarray(self.dirac_contract[i]['gammaMatrix']))
    #             contract_index +=  numbers_to_letters_dirac_Elliott([flv1,flv2]) 
    #             # contract_index +=  numbers_to_letters_dirac([flv1,flv2]) 
    #             contract_index += ","
    #     contract_index = contract_index[:-1]

    #     contract_index+='->'

    #     # contract_index += find_unpaired_lowercase_letters(contract_index)
    #     contract_index=find_unpaired_D_indices(contract_index)
    #     # if rank==0: print(contract_index)
    #     # MPI_print(contract_index)

    #     contract_index=physical_index_convert(contract_index)
    #     # if rank==0: print(contract_index)
    #     result = contract(contract_index,*involved_tensors,optimize='greedy', memory_limit=memory*1024**3 )
    #     # result = contract(contract_index,*involved_tensors,optimize='greedy' )
    #     if backend==cupy: return result.get()
    #     else: return result







    # def contract_by_indices(self, index_sequence,memory=16,dtype=None):
    def contract_by_indices(self, index_sequence,memory=16,dtype=np.complex128):
        """
        Contract tensors based on an index sequence
        
        Args:
            index_sequence: List of indices specifying which tensors to contract
                           (e.g., [1,2,4,5,6] for contracting vv[1,2] and vvv[4,5,6])
        
            dtype: Optional input dtype; host inputs are cast before GPU upload.

        Returns:
            Contracted tensor
        
        Raises:
            ValueError: If the index sequence doesn't match stored tensors
        """
        # Find which tensors contain these indices
        # comm,mpisize,rank = MPI_init(1)
        backend = include.get_backend()

        def contraction_array(tensor):
            # Cast host arrays BEFORE upload, avoiding a complex128 GPU copy.
            # dtype=None preserves the existing behavior for other callers.
            if dtype is not None and isinstance(tensor, np.ndarray):
                tensor = tensor.astype(dtype, copy=False)
            return backend.asarray(tensor, dtype=dtype)
        # print(backend)
        # if rank==0:print(index_sequence)

        if len(index_sequence) != len(set(index_sequence)): raise ValueError("There are repetitive quark" )

        involved_tensors = []
        involved_indices = []
        involved_opetors = []
        contract_index   = ""

        #! weave operators:
        for name_o, data in self.operator.items():
            indice  =  data['indice']
            exis_label = np.asarray(indice) * 0
            
            ii = -1
            for ind in indice:
                ii = ii + 1 
                if ind in index_sequence: exis_label[ii] = 1
                exis_label[ii] = 1  if ind in index_sequence else 0
            if ( exis_label.all() != (exis_label[0] * np.ones_like(exis_label[0])).all() ): raise ValueError("Error:Operator is not complete.")
            elif  (exis_label[0]==1): 
                involved_opetors.append(name_o)
                involved_tensors.append(contraction_array(data['tensor']))
                involved_indices.append(data['indice']) 
            else:  pass
        # if set(involved_indices) != set(index_sequence) : raise ValueError("Some index is wrong") 
            
        # print(involved_indices,involved_opetors)
        # for data in involved_tensors:  print(data.shape)
        # contract_index = convert_numbers_to_letters(involved_indices)
        contract_index = convert_numbers_to_flavour(involved_indices)
        # print(contract_index)
        contract_index += ","

        #!  weave perambulator:
        for i in range(len(index_sequence)//2):
            j = 2*i
            q     =  index_sequence[j]
            Aq    =  index_sequence[j+1]
            peram =  self.get_peram(q=q,Aq=Aq)  #(q,Aq)
            involved_tensors.append(contraction_array(peram))
            # contract_index +=  numbers_to_letters_peram([q,Aq]) 
            contract_index +=  numbers_to_letters_peram_Elliott([q,Aq]) 
            contract_index += ","
        #!  weave dirac matrix:
        for i in range(len(self.dirac_contract.keys())):
            # if rank==0:print(self.dirac_contract[i])
            [flv1,flv2] = self.dirac_contract[i]['DiQuark']
            b1 = (flv1 in index_sequence)
            b2 = (flv2 in index_sequence)
            if b1 != b2 : raise  ValueError
            elif b1:
                involved_tensors.append(contraction_array(self.dirac_contract[i]['gammaMatrix']))
                contract_index +=  numbers_to_letters_dirac_Elliott([flv1,flv2]) 
                # contract_index +=  numbers_to_letters_dirac([flv1,flv2]) 
                contract_index += ","
        contract_index = contract_index[:-1]

        contract_index+='->'

        # contract_index += find_unpaired_lowercase_letters(contract_index)
        contract_index=find_unpaired_D_indices(contract_index)
        # if rank==0: print(contract_index)
        # MPI_print(contract_index)

        contract_index=physical_index_convert(contract_index)
        # if rank==0: print(contract_index)
        result = contract(contract_index,*involved_tensors,optimize='greedy', memory_limit=memory*1024**3 )
        # result = contract(contract_index,*involved_tensors,optimize='greedy' )
        if backend==cupy: return result.get()
        else: return result

    def contract_by_indices_looptsnk(self, index_sequence, auto_cal_list, memory=16, dtype=None):
        """Contract all sink times in one batched einsum.

        ``auto_cal_list`` contains identically constructed ``Contract_BLD``
        objects, one for each sink time.  Tensors which touch the sink node are
        stacked on a common final axis and that axis is written directly into
        the contraction expression.  The returned final axis follows the
        order of ``auto_cal_list``.

        dtype: Optional contraction input dtype (np.complex64 or np.complex128).
            None preserves input precision. Host arrays are cast before upload.
        """
        if len(auto_cal_list) == 0:
            raise ValueError("auto_cal_list must contain at least one sink time")
        if len(index_sequence) != len(set(index_sequence)):
            raise ValueError("There are repetitive quark")

        backend = include.get_backend()

        def contraction_array(tensor):
            # Reduce host precision before transferring data to the GPU.
            if dtype is not None and isinstance(tensor, np.ndarray):
                tensor = tensor.astype(dtype, copy=False)
            return backend.asarray(tensor, dtype=dtype)

        loop_node = self.nodes[-1]
        loop_index = "T0"
        involved_tensors = []
        involved_indices = []
        tensor_indices = []
        has_loop_index = False

        # Cache the batched sink operators for the lifetime of this tsrc batch.
        # The same auto_cal_list is reused for every Feynman branch.  Perams
        # are intentionally kept temporary because most branches use distinct
        # quark-index pairs and caching them would multiply memory use.
        # Separate cached tensors by precision, backend, and CUDA device.
        cache_key = (
            tuple(id(auto_cal) for auto_cal in auto_cal_list),
            None if dtype is None else np.dtype(dtype).str,
            backend.__name__,
            int(cupy.cuda.runtime.getDevice()) if backend == cupy else None,
        )
        loop_cache = getattr(self, "_looptsnk_cache", {}).get(cache_key)
        if loop_cache is None:
            loop_cache = {"operators": {}}
            for name_o, data in self.operator.items():
                operator_nodes = {self.quarks[ind]['t'] for ind in data['indice']}
                if loop_node in operator_nodes:
                    loop_cache["operators"][name_o] = backend.stack(
                        [contraction_array(auto_cal.operator[name_o]['tensor'])
                         for auto_cal in auto_cal_list],
                        axis=-1,
                    )
            if not hasattr(self, "_looptsnk_cache"):
                self._looptsnk_cache = {}
            self._looptsnk_cache[cache_key] = loop_cache

        #! weave operators:
        for name_o, data in self.operator.items():
            indice = data['indice']
            exis_label = np.asarray(indice) * 0

            for ii, ind in enumerate(indice):
                exis_label[ii] = 1 if ind in index_sequence else 0
            if (exis_label.all() !=
                    (exis_label[0] * np.ones_like(exis_label[0])).all()):
                raise ValueError("Error:Operator is not complete.")
            elif exis_label[0] == 1:
                involved_indices.append(indice)
                operator_index = convert_numbers_to_flavour([indice])
                operator_nodes = {self.quarks[ind]['t'] for ind in indice}
                if loop_node in operator_nodes:
                    involved_tensors.append(loop_cache["operators"][name_o])
                    tensor_indices.append(operator_index + loop_index)
                    has_loop_index = True
                else:
                    involved_tensors.append(contraction_array(data['tensor']))
                    tensor_indices.append(operator_index)

        #! weave perambulator:
        for i in range(len(index_sequence)//2):
            j = 2*i
            q = index_sequence[j]
            Aq = index_sequence[j+1]
            peram_index = numbers_to_letters_peram_Elliott([q, Aq])
            peram_nodes = {self.quarks[q]['t'], self.quarks[Aq]['t']}
            if loop_node in peram_nodes:
                involved_tensors.append(backend.stack(
                    [contraction_array(auto_cal.get_peram(q=q, Aq=Aq))
                     for auto_cal in auto_cal_list],
                    axis=-1,
                ))
                tensor_indices.append(peram_index + loop_index)
                has_loop_index = True
            else:
                involved_tensors.append(contraction_array(self.get_peram(q=q, Aq=Aq)))
                tensor_indices.append(peram_index)

        #! weave dirac matrix:
        for i in range(len(self.dirac_contract.keys())):
            [flv1, flv2] = self.dirac_contract[i]['DiQuark']
            b1 = flv1 in index_sequence
            b2 = flv2 in index_sequence
            if b1 != b2:
                raise ValueError
            elif b1:
                involved_tensors.append(
                    contraction_array(self.dirac_contract[i]['gammaMatrix'])
                )
                tensor_indices.append(
                    numbers_to_letters_dirac_Elliott([flv1, flv2])
                )

        contract_index = ','.join(tensor_indices) + '->'
        contract_index = find_unpaired_D_indices(contract_index)
        if has_loop_index:
            contract_index += loop_index
        contract_index = physical_index_convert(contract_index)

        result = contract(
            contract_index,
            *involved_tensors,
            optimize='greedy',
            memory_limit=memory*1024**3,
        )
        if not has_loop_index:
            result = backend.stack([result] * len(auto_cal_list), axis=-1)
        if backend == cupy:
            return result.get()
        else:
            return result

    def contract_by_indices_loop_tcur(self, current_cals, index_sequence,
                                      current_operators, memory=8, dtype=None):
        """Contract all current times at fixed source and sink in one einsum.

        ``current_cals`` follows current-time order. ``current_operators``
        maps operator names to tensors stacked in that order on the last axis.
        The returned last axis has the same order. ``dtype=None`` preserves
        input precision; np.complex64 and np.complex128 select precision.
        """
        if not current_cals:
            raise ValueError("current_cals must contain at least one time")
        if len(index_sequence) != len(set(index_sequence)):
            raise ValueError("There are repetitive quark")

        backend = include.get_backend()

        def contraction_array(tensor):
            if dtype is not None and isinstance(tensor, np.ndarray):
                tensor = tensor.astype(dtype, copy=False)
            return backend.asarray(tensor, dtype=dtype)

        current_node = self.nodes[1]
        tensors = []
        indices = []
        has_tcur = False

        for name, data in self.operator.items():
            selected = [ind in index_sequence for ind in data['indice']]
            if any(selected) and not all(selected):
                raise ValueError("Error:Operator is not complete.")
            if not all(selected):
                continue
            label = convert_numbers_to_flavour([data['indice']])
            if any(self.quarks[ind]['t'] == current_node for ind in data['indice']):
                tensors.append(contraction_array(current_operators[name]))
                indices.append(label + 'T0')
                has_tcur = True
            else:
                tensors.append(contraction_array(data['tensor']))
                indices.append(label)

        for q, Aq in zip(index_sequence[::2], index_sequence[1::2]):
            label = numbers_to_letters_peram_Elliott([q, Aq])
            if current_node in (self.quarks[q]['t'], self.quarks[Aq]['t']):
                tensors.append(backend.stack(
                    [contraction_array(cal.get_peram(q=q, Aq=Aq))
                     for cal in current_cals],
                    axis=-1,
                ))
                indices.append(label + 'T0')
                has_tcur = True
            else:
                tensors.append(contraction_array(self.get_peram(q=q, Aq=Aq)))
                indices.append(label)

        for data in self.dirac_contract.values():
            flv1, flv2 = data['DiQuark']
            selected1 = flv1 in index_sequence
            selected2 = flv2 in index_sequence
            if selected1 != selected2:
                raise ValueError("Incomplete Dirac contraction")
            if selected1:
                tensors.append(contraction_array(data['gammaMatrix']))
                indices.append(numbers_to_letters_dirac_Elliott([flv1, flv2]))

        expression = find_unpaired_D_indices(','.join(indices) + '->')
        if has_tcur:
            expression += 'T0'
        expression = physical_index_convert(expression)
        result = contract(
            expression, *tensors, optimize='greedy',
            memory_limit=memory*1024**3,
        )
        if not has_tcur:
            result = backend.stack([result] * len(current_cals), axis=-1)
        return result.get() if backend == cupy else result

def print_dict_structure_with_types(d, indent=0):
    for key, value in d.items():
        print("  " * indent + f"{key}: ", end="")
        if isinstance(value, dict):
            print("dict")
            print_dict_structure_with_types(value, indent + 1)
        elif isinstance(value, (list, tuple, set)):
            print(f"{type(value).__name__}[{len(value)}]")
            if value and isinstance(value[0], (dict, list, tuple, set)):  # 如果元素仍可递归
                print_dict_structure_with_types({f"[{i}]": v for i, v in enumerate(value)}, indent + 1)
        else:
            print(type(value).__name__)  

def extract_numbers(self,quark_str: str) -> list:
    """
    Extract all numbers from a quark string and form a list

    Parameters:
    quark_str: A string containing quark tags, such as "u9,Au7,u3,Au8,u1,Au10,d2,Ad6"

    Returns:
    A list of extracted numbers, e.g., [9, 7, 3, 8, 10, 2, 6]
    """
    numbers = re.findall(r'\d+', quark_str)
    return [int(num) for num in numbers]
 
def extract_quark_info(quark_str):
    """
    Extract numbers and quark labels from a compact quark string.
    
    Args:
        quark_str: String like "u4d5u10Au1Ad5Au11"
        
    Returns:
        A tuple of two lists: (numbers, labels)
        e.g., ([4,5,10,1,5,11], ['u','d','u','Au','Ad','Au'])
    """
    # Find all quark/antiquark items with their numbers
    matches = re.findall(r'([A-Z]?[a-z]+)(\d+)', quark_str)
    
    # Separate into numbers and labels
    quarks  = []
    index   = []
    
    for q, num in matches:
        quarks.append(q)
        index.append(int(num))
    
    return  quarks,index

def convert_numbers_to_flavour(nested_list):
    """
    Convert a nested list of numbers to a letter string
    
    Args:
        nested_list: Nested list of numbers, e.g., [[1,2,3], [4,5]]
        
    Returns:
        Converted letter string, e.g., "ABC,DE"
        
    Rules:
        1. Numbers 1-26 correspond to A-Z respectively
        2. Inner list elements are concatenated, with groups separated by commas
    """
    result = []
    for group in nested_list:
        # Convert each number to corresponding uppercase letter
        # letters = [chr(num + 64) for num in group]
        letters = [ f"F{num}" for num in group]
        # Join letters into a string
        result.append(''.join(letters))
    # Join groups with commas
    return ','.join(result)





def convert_numbers_to_letters(nested_list):
    """
    Convert a nested list of numbers to a letter string
    
    Args:
        nested_list: Nested list of numbers, e.g., [[1,2,3], [4,5]]
        
    Returns:
        Converted letter string, e.g., "ABC,DE"
        
    Rules:
        1. Numbers 1-26 correspond to A-Z respectively
        2. Inner list elements are concatenated, with groups separated by commas
    """
    result = []
    for group in nested_list:
        # Convert each number to corresponding uppercase letter
        letters = [chr(num + 64) for num in group]
        # Join letters into a string
        result.append(''.join(letters))
    # Join groups with commas
    return ','.join(result)

def numbers_to_letters_peram(nums):
    lowercase_part = []
    uppercase_part = []
    
    for num in nums:
        if 1 <= num <= 26:
            lowercase_part.append(chr(ord('a') + num - 1))
            uppercase_part.append(chr(ord('A') + num - 1))
        else:   raise ValueError
    
    result = ''.join(lowercase_part) + ''.join(uppercase_part)
    return result

def numbers_to_letters_peram_Elliott(nums):
    lowercase_part = []
    uppercase_part = []
    
    for num in nums:
        lowercase_part.append('D'+str(num))
        uppercase_part.append('F'+str(num))
    
    result = ''.join(lowercase_part) + ''.join(uppercase_part)
    return result




def numbers_to_letters_dirac(nums):
    lowercase_part = []
    for num in nums:
        if 1 <= num <= 26: lowercase_part.append(chr(ord('a') + num - 1))
        else:   raise ValueError
    
    result = ''.join(lowercase_part) 
    return result


def numbers_to_letters_dirac_Elliott(nums):
    lowercase_part = []
    for num in nums:
        lowercase_part.append('D'+str(num))
    result = ''.join(lowercase_part) 
    return result


def find_unpaired_lowercase_letters(sequence):
    """
    Returns lowercase letters that appear exactly once in the sequence,
    ignoring uppercase letters and non-alphabetic characters.
    The result is sorted in alphabetical order (a-z).
    
    Args:
        sequence (str): Input string containing various characters
        
    Returns:
        str: String of unpaired lowercase letters in alphabetical order
    """
    # Count only lowercase letters
    letter_counts = Counter(char for char in sequence if char.islower())
    
    # Filter letters that appear exactly once and sort them
    unpaired_letters = [char for char, count in letter_counts.items() if count == 1]
    return ''.join(sorted(unpaired_letters))




def find_unpaired_D_indices(contraction_pattern):
    """
    Find unpaired D-type indices in a tensor contraction pattern and return them sorted numerically.
    
    Args:
        contraction_pattern (str): Tensor contraction pattern string, e.g., 
                                  'F1F2F3,F4F5,F6F7,F8F9F10,D1D4F1F4,D5D6F5F6,D7D8F7F8,D2D10F2F10,D3D9F3F9,D2D3,D4D5,D6D7,D8D9->'
    
    Returns:
        list: List of unpaired D-type indices sorted by numerical value (e.g., ['D1', 'D10'])
    """
    # Remove the trailing '->' if present
    pattern = contraction_pattern.rstrip('->')
    
    # Extract all indices (both input and output)
    all_indices = re.findall(r'[A-Za-z]\d+', pattern)
    
    # Count occurrences of each index
    index_count = Counter(all_indices)
    
    # Find D-type indices that appear only once (unpaired)
    unpaired_D_indices = [
        index for index, count in index_count.items() 
        if index.startswith('D') and count == 1
    ]
    
    # Sort by numerical value of the number part
    unpaired_D_indices.sort(key=lambda x: int(re.search(r'\d+', x).group()),reverse=True)  #decreasing sequence
    # unpaired_D_indices.sort(key=lambda x: int(re.search(r'\d+', x).group()))             #increasing sequence


    for _str in  unpaired_D_indices: contraction_pattern += _str
    
    return contraction_pattern

def physical_index_convert(physical_pattern):
    """
    Support physical identifiers (e.g., x0, t1, X0, T1, etc.) for tensor contraction.
    Maps all identifiers to sequential characters starting from lowercase 'a'.
    physical_pattern: String like 'x0x1t0, X0X1V0V1, t0p0->x0x1V0v1p0'
    Returns: Converted einsum pattern for opt_einsum
    """
    from collections import OrderedDict
    import string
    import re
    
    # 1. Extract all unique physical identifiers (both lowercase and uppercase)
    physical_dims = re.findall(r'[a-zA-Z]\d+', physical_pattern.replace(',', '').replace('->', ''))
    unique_dims = list(OrderedDict.fromkeys(physical_dims))
    
    # 2. Create mapping from physical identifiers to sequential characters
    # Use lowercase letters first, then uppercase letters, then digits
    available_chars = string.ascii_lowercase + string.ascii_uppercase + string.digits
    char_map = {}
    
    for idx, phys_dim in enumerate(unique_dims):
        if idx < len(available_chars):
            char_map[phys_dim] = available_chars[idx]
        else:
            raise ValueError(f"Too many physical dimensions. Need {len(unique_dims)} characters, but only {len(available_chars)} available")
    
    # 3. Convert physical pattern to opt_einsum recognizable pattern
    def replace_physical_dims(match):
        return char_map[match.group(0)]
    
    einsum_pattern = re.sub(r'[a-zA-Z]\d+', replace_physical_dims, physical_pattern)
    
    # 4. Print mapping information (for debugging)
    # print("Physical identifier mapping:")
    # for phys_dim, char in char_map.items():print(f"  {phys_dim} -> '{char}'")
    # print(f"Physical pattern: {physical_pattern}")
    # print(f"Converted pattern: {einsum_pattern}")
    
    return einsum_pattern
