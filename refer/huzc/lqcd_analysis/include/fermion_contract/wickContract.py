import re
from itertools   import permutations
from collections import defaultdict

import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol,Add

class WickContract():
    def __init__(self,process,str_src,str_snk,local_union,p=1):
        self.process =  process
        _char = process
        print('='*len(_char))
        print('='*len(_char))
        print(_char)
        print('='*len(_char))

        self.flavour_list = ['u','d','s','c']
        self.src         = str_src
        self.snk         = str_snk
        self.local_union = local_union
        self.c2  = self.snk+","+self.src
        self.origin_order = self.extract_numbers(self.c2)
        flavour_num = self.count_quarks(self.c2)
        # print(flavour_num)
        print("quark number on each flavour:")
        print("origin c2 :",self.c2)
        print(self.c2)

        self.regular_c2 = self.sort_quarks(self.c2) 
        _chra = "regular correlator:  ("+str(self.regular_c2)+")+ all permutation..."
        print('-'*len(_chra))
        print(_chra)
        print('-'*len(_chra))

        self.feynman_figure={}
        self.branches = set()
        self.para = p
        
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
    def pair_list(self,lst):   return [lst[i:i+2] for i in range(0, len(lst), 2)]

    def group_quark_lines(self,quark_lines, connected_points):
        # Step 1: Map each Point to its group index
        point_to_group = {}
        # print(connected_points)
        for group_idx, points in enumerate(connected_points):
            # print(group_idx,points)
            for point in points:
                point_to_group[point] = group_idx

        # Step 2: Initialize storage for grouped quark lines
        grouped_quark_lines = [[] for _ in range(len(connected_points))]

        # Step 3: Assign each quark line to the correct group
        for line in quark_lines:
            a, b = line
            group_a = point_to_group.get(a, -1)  # -1 if Point not found
            group_b = point_to_group.get(b, -1)

            if group_a == group_b and group_a != -1:
                grouped_quark_lines[group_a].append(line)
            else:
                print(f"Warning: Quark line {line} spans multiple groups or has unknown Points.")

        return grouped_quark_lines


    def count_quarks(self, quark_str: str,info=False) -> dict:
        import re
        from collections import defaultdict

        """
        Count the number of each type of quark and antiquark in a string.

        Parameters:
        quark_str: A string containing quark tags, such as "Au1,u2,d3,Ad4,s5,Ac6,c7"

        Returns:
        A dictionary containing counts of each quark type, formatted as:
        {
            'u': {'quark': number of u quarks, 'antiquark': number of anti-u quarks},
            'd': {'quark': number of d quarks, 'antiquark': number of anti-d quarks},
            's': {'quark': number of s quarks, 'antiquark': number of anti-s quarks},
            'c': {'quark': number of c quarks, 'antiquark': number of anti-c quarks}
        }

        Example:
        >>> count_quarks("Au1,u2,d3,Ad4,s5,Ac6,c7")
        {
            'u': {'quark': 1, 'antiquark': 1},
            'd': {'quark': 1, 'antiquark': 1},
            's': {'quark': 1, 'antiquark': 0},
            'c': {'quark': 1, 'antiquark': 1}
        }
        """

        # Initialize result dictionary
        quark_lib = {
            'u': {'quark': 0, 'antiquark': 0},
            'd': {'quark': 0, 'antiquark': 0},
            's': {'quark': 0, 'antiquark': 0},
            'c': {'quark': 0, 'antiquark': 0}
        }

        pattern = r'([A-Z]?[a-z]+)\d+'    # Regex pattern to match all quark tags
        matches = re.findall(pattern, quark_str)

        for quark in matches:
            if quark.startswith('A'):  # Antiquark
                q_type = quark[1:]     # Extract flavor
                if q_type in quark_lib:
                    quark_lib[q_type]['antiquark'] += 1
            else:  # Quark
                if quark in quark_lib:
                    quark_lib[quark]['quark'] += 1

        # Check quark-antiquark pairing
        for q in ['u', 'd', 's', 'c']:
            if quark_lib[q]['quark'] != quark_lib[q]['antiquark']:
                print(f"Error: {q} pairing is wrong.")
                raise ValueError(f"Error: {q} pairing is wrong.")

        if info:
            print("---------------------------------")
            for quark in self.flavour_list: 
                print(quark, ":", quark_lib[quark])
            print("---------------------------------")

        return quark_lib

    def permutation_sign(self, original, target):
        """
        Calculate the sign (parity) of a permutation swap.

        Parameters:
        original: The original permutation, e.g., [1,2,3,4,5]
        target: The target permutation, e.g., [2,3,1,5,4]

        Returns:
        A tuple (number_of_swaps, sign)
        The sign is +1 (even permutation) or -1 (odd permutation)

        Example:
        >>> permutation_sign([1,2,3,4,5], [2,3,1,5,4])
        (3, -1)
        because it requires 3 swaps (an odd number)
        """

        if sorted(original) != sorted(target):
            raise ValueError("The numerical elements in the lists are different")

        # Create a mapping from element to its position in target permutation
        pos_map = {val: idx for idx, val in enumerate(target)}

        # Copy original list to avoid modifying input
        arr = original.copy()
        n = len(arr)
        swap_count = 0

        for i in range(n):
            # Find the correct position of current element in target permutation
            correct_pos = pos_map[arr[i]]

            # If current position is not correct, perform swaps
            while i != correct_pos:
                swap_count += 1
                # Swap current element with the element in its correct position
                arr[i], arr[correct_pos] = arr[correct_pos], arr[i]
                # Update the correct position of current element
                correct_pos = pos_map[arr[i]]

        # Sign is determined by parity of swap count
        sign = -1 if swap_count % 2 else 1
        return (swap_count, sign)

    def sort_quarks(self, quark_str: str) -> str:
        import re
        from collections import defaultdict

        """
        Sort the quark string into an alternating pattern of quarks and antiquarks, arranged in the order u, d, s, c.

        Parameters:
            quark_str: A string containing quark labels, e.g., "u2,Au1,d3,Ad4,s5,Ac6"

        Returns:
            The sorted string, e.g., "Au1,u2,Ad4,d3,Ac6,s5"

        Rules:
            1. Arrange in the order of quark types: u, d, s, c
            2. Within each quark type, alternate between quarks and antiquarks (quark first)
            3. For quarks of the same type, sort by ascending numerical order
        """

        # Parse the string to extract all quarks
        pattern = r'([A-Z]?[a-z]+)(\d+)'
        matches = re.findall(pattern, quark_str)

        # Categorize and store quarks
        quark_dict = defaultdict(lambda: {'quarks': [], 'antiquarks': []})

        for q_type, q_num in matches:
            num = int(q_num)
            if q_type.startswith('A'):  # Antiquark
                base_type = q_type[1:]  # Remove 'A' prefix
                if base_type in ['u', 'd', 's', 'c']:
                    quark_dict[base_type]['antiquarks'].append((num, f"{q_type}{num}"))
            else:  # Regular quark
                if q_type in ['u', 'd', 's', 'c']:
                    quark_dict[q_type]['quarks'].append((num, f"{q_type}{num}"))

        # Sort quarks within each type by their numbers
        for q_type in quark_dict:
            quark_dict[q_type]['antiquarks'].sort()
            quark_dict[q_type]['quarks'].sort()

        # Build result in u,d,s,c order
        ordered_types = ['u', 'd', 's', 'c']
        result = []

        for q_type in ordered_types:
            if q_type not in quark_dict:
                continue
            
            antiquarks = quark_dict[q_type]['antiquarks']
            quarks = quark_dict[q_type]['quarks']

            # Interleave quarks and antiquarks (quark first)
            pairs = zip(quarks, antiquarks) if len(antiquarks) <= len(quarks) else zip(quarks, antiquarks + [None])

            for q, aq in pairs:
                result.append(q[1])      # Quark
                if aq is not None:
                    result.append(aq[1])  # Antiquark

            # Handle remaining unpaired quarks
            if len(antiquarks) > len(quarks):
                for aq in antiquarks[len(quarks):]:
                    result.append(aq[1])
            elif len(quarks) > len(antiquarks):
                for q in quarks[len(antiquarks):]:
                    result.append(q[1])

        return ','.join(result)


    def generate_paired_permutations_fixed_antiquarks(self) -> dict:
        """
        Generate permutations while keeping antiquarks fixed, only swapping quarks.

        Parameters:
            quark_str: Sorted quark string (quarks first, antiquarks second)
                      e.g. "u1,Au7,d2,Ad5,d3,Ad6"

        Returns:
            A dictionary containing permutation cases for each quark type:
            {
                'u': [['u1,Au7']],
                'd': [['d2,Ad5,d3,Ad6'], ['d3,Ad5,d2,Ad6']],
                's': [],
                'c': []
            }
        """
        # Parse string to extract all quarks
        quark_str = self.regular_c2
        pattern = r'([A-Z]?[a-z]+)(\d+)'
        matches = re.findall(pattern, quark_str)

        # Store quark-antiquark pairing relationships
        quark_pairs = defaultdict(list)
        current_quarks = []

        # First establish quark-antiquark pairings
        for q_type, q_num in matches:
            if q_type.startswith('A'):  # Antiquark
                base_type = q_type[1:]
                if base_type in ['u', 'd', 's', 'c']:
                    # Find matching quark
                    for i, (q, q_str) in enumerate(current_quarks):
                        if q == base_type:
                            # Create pair (quark string, antiquark string)
                            paired = (q_str, f"{q_type}{q_num}")
                            quark_pairs[base_type].append(paired)
                            current_quarks.pop(i)
                            break
            else:  # Regular quark
                if q_type in ['u', 'd', 's', 'c']:
                    current_quarks.append((q_type, f"{q_type}{q_num}"))

        # Generate all permutations for each quark type (only swapping quarks, antiquarks fixed)
        self.quark_sort = {q_type: [] for q_type in ['u', 'd', 's', 'c']}

        for q_type in quark_pairs:
            pairs = quark_pairs[q_type]
            # Extract quark parts for permutation
            quarks = [pair[0] for pair in pairs]
            antiquarks = [pair[1] for pair in pairs]

            # Generate all possible quark permutations (remove duplicates)
            seen = set()
            for perm in permutations(quarks):
                if perm not in seen:
                    seen.add(perm)
                    # Rebuild full sequence (maintaining original antiquark order)
                    new_sequence = []
                    for i, q in enumerate(perm):
                        new_sequence.append(f"{q},{antiquarks[i]}")
                    self.quark_sort[q_type].append(','.join(new_sequence))
        return 0
    
    def quark_string_to_pairs(self,quark_str):
        """
        Convert a quark string into a list of number pairs representing quark-antiquark pairs.

        Args:
            quark_str: String like "u3,Au7,u1,Au8,d9,Ad4,d5,Ad6,d2,Ad10"

        Returns:
            List of number pairs like [[3,7],[1,8],[9,4],[5,6],[2,10]]
        """
        # Find all quark/antiquark items with their numbers
        items = re.findall(r'([A-Z]?[a-z]+)(\d+)', quark_str)

        # Separate into quarks and antiquarks
        quarks = []
        antiquarks = []

        for q_type, num in items:
            if q_type.startswith('A'):  # Antiquark
                antiquarks.append((q_type[1:], int(num)))  # Remove 'A' prefix
            else:  # Quark
                quarks.append((q_type, int(num)))

        # Pair them together by type
        pairs = []
        for q_type in ['u', 'd', 's', 'c']:  # Check all possible quark types
            # Get all quarks and antiquarks of this type
            q_nums  = [num for typ, num in quarks if typ == q_type]
            aq_nums = [num for typ, num in antiquarks if typ == q_type]

            # Pair them together
            for q, aq in zip(q_nums, aq_nums):
                pairs.append([q, aq])

        return pairs


    # def print_contra(self,quark_permutaion): 
    def generate_feynFig(self,): 

        quark_permutaion = self.quark_sort
        
        qlist  = quark_permutaion.keys()
        ifla = [0,0,0,0]

        iq = -1
        for q in qlist: 
            iq = iq + 1
            ifla[iq] = len(quark_permutaion[q])
            # print(q,":",quark_permutaion[q])


        # print(ifla)

        fla_list = [-1,-1,-1,-1]

        if ifla[0]==0:  ulist = [-1]
        else:  ulist = list(range(ifla[0]))
        # print(ulist)

        if ifla[1]==0:  dlist = [-1]
        else:  dlist = list(range(ifla[1]))
        # print(dlist)

        if ifla[2]==0:  slist = [-1]
        else:  slist = list(range(ifla[2]))
        # print(slist)

        if ifla[3]==0:  clist = [-1]
        else:  clist = list(range(ifla[3]))
        # print(clist)

        # feyn_figure = {}

        nf  = -1     #label of figure 
        for iu in ulist:
            if iu != -1 :  fig_u =  quark_permutaion['u'][iu]
            else:          fig_u =  ""
            for id in dlist:
                if id != -1 : fig_ud  = fig_u +  f",{quark_permutaion['d'][id]}" 
                else:         fig_ud  = fig_u
                for iS in slist:
                    if iS !=-1 : fig_uds = fig_ud +  f",{quark_permutaion['s'][iS]}"  
                    else:        fig_uds = fig_ud 
                    for ic in clist:
                        if ic !=-1: fig_udsc = fig_uds + f",{quark_permutaion['c'][ic]}"   
                        else :      fig_udsc = fig_uds 
                        nf += 1
                        num_list   = self.extract_numbers(fig_udsc)
                        pari_list  = self.pair_list(num_list)
                        [con,sign] = self.permutation_sign(original=self.origin_order,target=num_list)

                        prop_line   = self.quark_string_to_pairs(fig_udsc)
                        conn_figure = count_space_points(self.origin_order, prop_line+self.local_union)
                        root, conn_mods = conn_figure
                        # if   sign == -1: print(f"-({fig_udsc})","connected part ",conn_figure)
                        # elif sign ==  1: print(f"+({fig_udsc})","connected part ",conn_figure)
                        connect_parts = self.group_quark_lines(pari_list,conn_mods)

                        sub_feyn = {}
                        sub_feyn.update({'coefficient': sign*self.para })
                        # sub_feyn.update({"connected branches":{}})
                        sub_feyn.update({"component":{}})
                        # for icon,component in enumerate(connect_parts):    sub_feyn['component'][icon] =  component
                        _set_element  = set()
                        for icon,component in enumerate(connect_parts):    
                            _set_element.add(frozenset( tuple(li) for li in component ) )
                        sub_feyn['component']  =  _set_element 
                        self.feynman_figure[nf] =  sub_feyn 
        # print(self.feynman_figure)
        return self.feynman_figure

    def show_feynman_figure(self,):
        print("==================================================")
        nf = len(self.feynman_figure)
        print(f"there are {nf} feynman figure totally!")
        for f in range(nf):
            print("===============================")
            print(f"sub-Figure {f}: ")
            sub_fig = self.feynman_figure[f]
            print(f"    coefficient: {sub_fig['coefficient']}")
            # nc = len(sub_fig['connected branches'])    #label of branches
            # nc = len(sub_fig['component'])    #label of branches
            ic = -1
            for component in sub_fig['component']:
                ic += 1
                # print("    component",ic,':', sub_fig['component'][ic])
                print("    component",ic,':', component)


        print("==================================================")
        return 0
    
    def collect_connected_branch(self):
        nf = len(self.feynman_figure)
        for f in range(nf):
            sub_fig = self.feynman_figure[f]
            # nc = len(sub_fig['component'])    #label of branches
            # for ic in range(nc):
            #     _bra = sub_fig['component'][ic]
            #     _set_element = frozenset( tuple(li) for li in _bra   )
            #     self.branches.add(_set_element)
            for component in sub_fig['component']:
                self.branches.add(component)
        # self.get_branches()
        print("--------------------------------------------------")
        print(f"theren are {len(self.branches)} component need to be calculated.")
        print("--------------------------------------------------")
        for i, branch_set in enumerate(self.branches): print(f"{i}:",branch_set)
        print("--------------------------------------------------")

        return 0

    def get_branches(self): return self.branches

    def show_branches(self):
        print(f"theren are {len(self.branches)} component need to be calculated.")
        print("--------------------------------------------------")
        for i, branch_set in enumerate(self.branches): print(f"{i}:",branch_set)
        print("--------------------------------------------------")
        return 0




class DSU:           #(Disjoint Set Union)
    def __init__(self,points):
        self.parent = {}
        self.rank = {}
        for point in points:  self.find(point)  # This will initialize the point if not already present
    
    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # Path compression
        return self.parent[x]
    
    def union(self, x, y):
        x_root = self.find(x)
        y_root = self.find(y)
        if x_root == y_root:
            return
        # Union by rank
        if self.rank[x_root] < self.rank[y_root]:
            self.parent[x_root] = y_root
        else:
            self.parent[y_root] = x_root
            if self.rank[x_root] == self.rank[y_root]:
                self.rank[x_root] += 1

def count_space_points(points, groups):
    dsu = DSU(points)
    # Perform unions based on groups
    for group in groups:
        if len(group) < 2: continue  # At least two points to form a group
        first = group[0]
        for point in group[1:]:
            dsu.union(first, point)
    # Count unique roots for the points in the point set
    roots = set()
    for point in points:
        roots.add(dsu.find(point))
    
    # Group points by their root parent
    components = {}
    for point in points:
        root = dsu.find(point)
        if root not in components:
            components[root] = []
        components[root].append(point)
    # Convert the dictionary values to a list of lists
    connected_components = list(components.values())
    return len(roots),connected_components


class CollectorBranch:
    def __init__(self,):
        self.process      = {}
        self.all_branches = set()
        self.tensor_set   = {}
        self.gamma_set    = {}

    def add_process(self,feynman):
        pro_name = feynman.process
        self.process[pro_name] = feynman
    
    def collect(self):
        for key,pro in self.process.items(): 
            self.all_branches = self.all_branches.union( pro.get_branches() )
        # print(self.all_branches)
    


    def show_branches(self):
        print("==================================================")
        print(f"theren are {len(self.process)}  process need to be calculated.")
        for pro in self.process.keys():
            print(pro)
        print("--------------------------------------------------")
        print(f"theren are {len(self.all_branches)} component need to be calculated.")
        print("--------------------------------------------------")
        for i, branch_set in enumerate(self.all_branches): print(f"{i}:",branch_set)
        print("--------------------------------------------------")
        return 0
    def get_branches(self): 
        return self.all_branches

    def collet_tensor(self,tensor):   
        self.tensor_set.update(tensor)
        return 0
    def get_tensor(self):      
        return self.tensor_set
    def collet_gamma(self,gamma):     
        self.gamma_set.update(gamma)
    def get_gamma(self):            
        return self.gamma_set
    def show_operator(self):
        print("------------------------------------------------------")
        for k in self.tensor_set.keys(): 
            print('||',k,'||:\n\tTensor:',self.tensor_set[k],'\n\tGamma:',self.gamma_set[k])
            print("------------------------------------------------------")
        return None
    def get_momlist(self,tensor_cla:str="VDV"):
        assert tensor_cla in ["VDV","VVV"]
        momlist = set()
        for k in self.tensor_set.keys(): 
            if self.tensor_set[k]["TensorClass"] == tensor_cla:
                momlist.add(tuple(self.tensor_set[k]['mom']))
            # print('||',k,'||:\n\tTensor:',self.tensor_set[k],'\n\tGamma:',self.gamma_set[k])
            # print("------------------------------------------------------")
        return momlist
        





import sympy as sp

def extract_term_coeff_and_symbols(term):
    """
    Extract coefficient and symbol string from sympy expression, 
    handling complex numbers by extracting I to coefficient.
    Coefficient is converted to Python complex type.
    
    Parameters:
    term: sympy expression term
    
    Returns:
    (coefficient, symbol_string): coefficient as complex and symbol string
    """
    # If it's a number, return directly
    if term.is_Number:
        return complex(term), ""
    
    # Handle imaginary unit I
    if term == sp.I:
        return 1j, ""
    
    # If it's a single symbol
    if term.is_Symbol:
        return 1+0j, term.name
    
    # Handle multiplication
    if term.is_Mul:
        coeff = 1+0j  # Start with complex 1
        symbol_parts = []
        has_imaginary = False
        
        for arg in term.args:
            if arg.is_Number:
                coeff *= complex(arg)
            elif arg == sp.I:
                # Extract imaginary unit to coefficient
                has_imaginary = True
            elif arg.is_Symbol:
                symbol_parts.append(arg.name)
            elif arg.is_negative and len(arg.args) == 1:
                # Handle negative sign
                coeff *= -1
                if arg.args[0].is_Symbol:
                    symbol_parts.append(arg.args[0].name)
                elif arg.args[0] == sp.I:
                    has_imaginary = True
                else:
                    # Recursively process inner expression
                    sub_coeff, sub_symbols = extract_term_coeff_and_symbols(arg.args[0])
                    coeff *= sub_coeff
                    symbol_parts.append(sub_symbols)
            else:
                # Recursively process other expressions
                sub_coeff, sub_symbols = extract_term_coeff_and_symbols(arg)
                coeff *= sub_coeff
                symbol_parts.append(sub_symbols)
        
        # Combine symbol parts and apply imaginary unit
        symbol_string = ''.join(symbol_parts)
        if has_imaginary:
            coeff = coeff * 1j
        
        return coeff, symbol_string
    
    # Handle power expressions (like b^2)
    if term.is_Pow:
        base, exp = term.args
        if base.is_Symbol:
            return 1+0j, f"{base.name}^{exp}"
        else:
            # Recursively process base
            sub_coeff, sub_symbols = extract_term_coeff_and_symbols(base)
            return sub_coeff, f"({sub_symbols})^{exp}"
    
    # Handle addition or other operations (should not appear in expanded terms theoretically)
    return 1+0j, str(term)




# def extract_term_coeff_and_symbols(term):
#     """
#     Extract coefficient and symbol string from sympy expression
    
#     Parameters:
#     term: sympy expression term
    
#     Returns:
#     (coefficient, symbol_string): coefficient and symbol string
#     """
#     # If it's a number, return directly
#     if term.is_Number:
#         return term, ""
    
#     # If it's a single symbol
#     if term.is_Symbol:
#         return 1, term.name
    
#     # Handle multiplication
#     if term.is_Mul:
#         coeff = 1
#         symbol_parts = []
        
#         for arg in term.args:
#             if arg.is_Number:
#                 coeff *= arg
#             elif arg.is_Symbol:
#                 symbol_parts.append(arg.name)
#             elif arg.is_negative and len(arg.args) == 1:
#                 # Handle negative sign
#                 coeff *= -1
#                 if arg.args[0].is_Symbol:
#                     symbol_parts.append(arg.args[0].name)
#                 else:
#                     # Recursively process inner expression
#                     sub_coeff, sub_symbols = extract_term_coeff_and_symbols(arg.args[0])
#                     coeff *= sub_coeff
#                     symbol_parts.append(sub_symbols)
#             else:
#                 # Recursively process other expressions
#                 sub_coeff, sub_symbols = extract_term_coeff_and_symbols(arg)
#                 coeff *= sub_coeff
#                 symbol_parts.append(sub_symbols)
        
#         # Combine symbol parts
#         symbol_string = ''.join(symbol_parts)
#         return coeff, symbol_string
    
#     # Handle addition or other operations (should not appear in expanded terms theoretically)
#     return 1, str(term)

class ME_QCD:
    def __init__(self,ope_pro:symbols,local_union):
        if not (isinstance(ope_pro, Mul) or isinstance(ope_pro, Add)) : raise TypeError(f"OPE production [{type(ope_pro)}] is not a 'Mul' lass")
        self.ope_pro= ope_pro
        self.process= ope_pro
        print("The vacuum matrix is <",self.ope_pro,">")
        self.showME()
        self.feynman_figure = {}
        self.component= set()
        self.local_union = local_union
    
    def showME(self):  
        str_ = "    The vacuum matrix is <"+str(self.ope_pro)+">     "
        la = "#"*len(str_)
        print(la)
        print(str_)
        print(la)


    def expand_product(self):
        """
        Expand the product in more detail, splitting symbol names like 'Ad1d2*Au3u4' into 'Ad1d2Au3u4'
        """
        expanded = sympy.expand(self.ope_pro)
        terms = expanded.as_ordered_terms()

        results = []
        for term in terms:
            print(term)
            coefficient, symbol_string = extract_term_coeff_and_symbols(term)
            results.append((coefficient, symbol_string))

        self.sub_ME = {}
        print("\nSub Matrix Elements:")
        for i, (coeff, sym_str) in enumerate(results, 0):
            print(f"{i}. Coefficient: {coeff}, ME: '<{sym_str}>'")
            self.sub_ME.update({i: {'coeff': coeff, 'str': sym_str}})
        return 0
   
    def gene_Feyn(self):

        def remove_zero_coefficient_components(input_dict):
            """
            Remove components with coefficient equal to zero

            Parameters:
            input_dict: Input dictionary

            Returns:
            New dictionary with zero-coefficient components removed
            """
            result = {}

            for key, value in input_dict.items():
                # Check if coefficient is not equal to zero (considering floating point precision)
                if abs(value['coefficient']) > 1e-10:
                    new_key = len(result)
                    result[new_key] = value

            return result

        print("\n\n==============================")
        print("Information of each term:")
        for i in range(len(self.sub_ME)):
            srcsnk = self.sub_ME[i]['str']
            wick = WickContract(f'sub—ME{i}:{srcsnk}','',srcsnk,local_union=self.local_union,p=self.sub_ME[i]['coeff'])
            wick.generate_paired_permutations_fixed_antiquarks()
            wick.generate_feynFig()
            nf = len(wick.feynman_figure)
            print(f"there are {nf} feynman figure in this term.\n")
            # wick.show_feynman_figure()
            self.feynman_figure = merge_dictionaries(self.feynman_figure,wick.feynman_figure)
        print("END:Information of each term.")
        print("==============================\n\n")
        self.feynman_figure = merge_similar_components_frozenset(self.feynman_figure)
        self.feynman_figure = remove_zero_coefficient_components(self.feynman_figure)
        return 0

    def show_feynman_figure(self,index=-1):
        if index == -1:
            # print("==================================================")
            print("vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv")
            nf = len(self.feynman_figure)
            print(f"there are {nf} feynman diagram in this vacuum ME totally!")
            for f in range(nf):
                print("===============================")
                print(f"sub-Diagram {f}: ")
                sub_fig = self.feynman_figure[f]
                print(f"    coefficient: {sub_fig['coefficient']}")
                ic = -1
                for component in sub_fig['component']:
                    ic += 1
                    print("    component",ic,':', component)
            print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        else:
            f = index
            print("vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv")
            print(f"sub-Diagram {f}-th: ")
            sub_fig = self.feynman_figure[f]
            print(f"    coefficient: {sub_fig['coefficient']}")
            ic = -1
            for component in sub_fig['component']:
                ic += 1
                print("    component",ic,':', component)
            print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        return 0

    def collect_components(self):
        nf = len(self.feynman_figure)
        for f in range(nf):
            sub_fig = self.feynman_figure[f]
            for component in sub_fig['component']:  self.component.add(component)
        print("--------------------------------------------------")
        print(f"theren are {len(self.component)} component need to be calculated.")
        print("--------------------------------------------------")
        for i, branch_set in enumerate(self.component): print(f"{i}:",branch_set)
        print("--------------------------------------------------")

        return 0

    def show_branches(self):
        print(f"theren are {len(self.component)} component need to be calculated.")
        print("--------------------------------------------------")
        for i, branch_set in enumerate(self.component): print(f"{i}:",branch_set)
        print("--------------------------------------------------")
        return 0
    def get_branches(self): return self.component






def merge_dictionaries(dict1, dict2):
    """
    Merge two dictionaries and sequentially renumber the keys

    Parameters:
    dict1: First dictionary
    dict2: Second dictionary

    Returns:
    New dictionary with merged and renumbered keys
    """
    result = dict1.copy()  # Copy the first dictionary

    # Get the maximum key value from the first dictionary
    if result:
        max_key = max(result.keys())
    else:
        max_key = -1

    # Merge the second dictionary with renumbered keys
    for key, value in dict2.items():
        new_key = max_key + 1
        result[new_key] = value
        max_key = new_key  # Update the max key for next iteration

    return result


def merge_similar_components_frozenset(input_dict):
    """
    Merge similar terms based on frozenset format components, adding coefficients

    Parameters:
    input_dict: Input dictionary with components as sets containing frozensets

    Returns:
    New dictionary with merged terms
    """
    # Mapping from components to keys
    component_map = {}
    result = {}

    for key, value in input_dict.items():
        component = value['component']
        coefficient = value['coefficient']

        # Convert component to hashable frozenset format
        # Since component is already a set containing frozensets, we can use frozenset directly
        component_key = frozenset(component)

        # If this component already exists, merge coefficients
        if component_key in component_map:
            existing_key = component_map[component_key]
            result[existing_key]['coefficient'] += coefficient
        else:
            # Create new entry
            new_key = len(result)
            result[new_key] = {
                'coefficient': coefficient,
                'component': component  # Use original component (already a set)
            }
            component_map[component_key] = new_key

    return result

