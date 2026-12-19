import include.include_general as general
import include.wrt_xml.xml_general as xml_general
import include.wrt_xml.contraction as contraction

import numpy
import os
import sys



def main():
    import include.clover.include_information_clover as inf_clover
    ens       = int(sys.argv[1])
    cfg_list  = int(sys.argv[2]) 
    print(f"""\
<?xml version="1.0"?>
<chroma>
<annotation>
    Calculate soft function
</annotation>
<Param> 
    <InlineMeasurements>

    """)
    

    ens_clover  = inf_clover.Information_clover()
    cfg_name    = ens_clover.setup["cfg_name"][ens]
    cfg_bfn_arr = ens_clover.setup["cfg_bfn_arr"][ens]
    cfg_size    = [int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nt'][ens])]

    output_path = general.mk_outpath("output",cfg_bfn_arr,cfg_list)

    gauge_file_path = f"/public/home/huzc/data/cfg_folder/{cfg_name}/{cfg_name}_cfg_{cfg_list}.lime" 
    if not os.path.exists(gauge_file_path):
        print(f"error: gauge file [{gauge_file_path}] did not exists" ) 
        raise ValueError
    path_prop = f"./prop_folder/{cfg_name}/Propagators/{cfg_list}/"
    mom = 0
    tsrc = 0


    def core_contrac(mom_list,tsrc):
        #read propagator 
        path_prop1 = f"{path_prop}/prop_{cfg_list}_CoulombWall_t{tsrc}-n1_P{p_quark}_m-0.2770_single"
        xml_general.QIO_read(prop1_id,"LatticePropagator",path_prop1)
        if not prop1_id==prop2_id:
            path_prop2 = f"{path_prop}/prop_{cfg_list}_CoulombWall_t{tsrc}-n1_P{p_antiq}_m-0.2770_single"
            xml_general.QIO_read(prop2_id,"LatticePropagator",path_prop2)
        
        outfile = f"{output_path}/Twopt_{cfg_name}_cfg{cfg_list}_P{mom}_ds100001515_tsrc{tsrc}_m-0.2770_psk.iog"
        #contraction
        contraction.hadron_spec_v2(prop1_id,prop2_id,"100001515",mom_list,cfg_list,outfile)
        #delete prop
        xml_general.erase(prop1_id)
        if not prop1_id==prop2_id:
            xml_general.erase(prop2_id)

 
    for mom in range(0,5):
        if mom==0:
            p_quark = 0
            p_antiq = 0
            prop1_id = "prop1" 
            prop2_id = "prop1" 
            mom_list = 505050
        if mom==1:
            p_quark = 1
            p_antiq = 0
            prop1_id = "prop1" 
            prop2_id = "prop2" 
            mom_list = 505051
        if mom==2:
            p_quark = 1
            p_antiq = -1
            prop1_id = "prop1" 
            prop2_id = "prop2" 
            mom_list = 505052
        if mom==3:
            p_quark = 2
            p_antiq = -1
            prop1_id = "prop1" 
            prop2_id = "prop2" 
            mom_list = 505053
        if mom==4:
            p_quark = 2
            p_antiq = -2
            prop1_id = "prop1" 
            prop2_id = "prop2" 
            mom_list = 505054
        core_contrac(mom_list,tsrc)


    print(f"""
    </InlineMeasurements>
    <nrow>{cfg_size[0]} {cfg_size[1]} {cfg_size[2]} {cfg_size[3]}</nrow>
</Param>

    <Cfg>
    <cfg_type>SZINQIO</cfg_type>
        <cfg_file>{gauge_file_path}</cfg_file>
        <parallel_io>true</parallel_io>
    </Cfg>

</chroma>

    """)






if __name__ == '__main__':
    main()