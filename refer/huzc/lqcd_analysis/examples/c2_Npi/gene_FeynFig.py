import sys
lqcd_analysis = "../../"
sys.path.append(lqcd_analysis) 
import include
import pickle

_process =  "proton -->> pronton"
# str_src  = "Au4,Ad5,Au6"
# str_snk  = "u1,u2,d3"
str_src  = "Au4Ad5Au6"
str_snk  = "u1u2d3"
local_union = [  [1,2,3],[4,5,6] ]
p2p = include.WickContract(_process,str_src,str_snk,local_union,p=1)
quark_sort = p2p.generate_paired_permutations_fixed_antiquarks()
p2p.generate_feynFig()
p2p.show_feynman_figure()
p2p.collect_connected_branch()
pickle.dump(p2p,open("p2p.pkl",'wb'))

_process =  "Pion(Au5u) Proton -->> Pion(Au5u)  Pronton"
str_src = "Au6,u7,Au8,Ad9,Au10"
str_snk = "u1,u2,d3,Au4,u5"
local_union = [  [1,2,3],[4,5], [6,7],[8,9,10] ]
proton_pi  = include.WickContract(_process,str_src,str_snk,local_union,p=1)
quark_sort = proton_pi.generate_paired_permutations_fixed_antiquarks()
proton_pi.generate_feynFig()
proton_pi.show_feynman_figure()
proton_pi.collect_connected_branch()
pickle.dump(proton_pi,open("proton_pi.pkl",'wb'))

_process =  "Pion+ Neutron  -->> Pion+ Neutron "
str_src  = "Au6,d7,Au8,Ad9,Ad10"
str_snk  = "d1,u2,d3,Ad4,u5"
local_union = [  [1,2,3],[4,5],[6,7],[8,9,10] ]
Npi2Npi  = include.WickContract(_process,str_src,str_snk,local_union,p=1)
Npi2Npi  = include.WickContract(_process,str_src,str_snk,local_union,p=1)
quark_sort = Npi2Npi.generate_paired_permutations_fixed_antiquarks()
Npi2Npi.generate_feynFig()
Npi2Npi.show_feynman_figure()
Npi2Npi.collect_connected_branch()
pickle.dump(Npi2Npi,open("Npi2Npi.pkl",'wb'))

# quark_sort = Npi2Npi.generate_paired_permutations_fixed_antiquarks()
# Npi2Npi.generate_feynFig()
# Npi2Npi.show_feynman_figure()
# Npi2Npi.collect_connected_branch()

# import pickle
# pickle.dump(p2p,open("PionNeutron2PionNeutron.pkl",'wb'))




