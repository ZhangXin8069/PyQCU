import numpy
import os
import sys
import include.include_general as general
import include.wrt_xml.xml_general as xml_general
import include.wrt_xml.propagator as prop
import include.wrt_xml.contraction as contraction


def main():
    
    import include.clover.include_information_clover as inf_clover
    # import wrt_ini

    ens         = int(sys.argv[1])
    cfg_list    = int(sys.argv[2])
    output_path = sys.argv[3]


    ens_clover  = inf_clover.Information_clover()
    cfg_name    = ens_clover.setup["cfg_name"][ens]
    cfg_bfn_arr = ens_clover.setup["cfg_bfn_arr"][ens]
    cfg_size    = [int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nt'][ens])]
    gauge_file_path = f"./cfg_folder/{cfg_name}/{cfg_name}_cfg_{cfg_list}.lime" 


    # output_path = general.mk_outpath("./out_qusi-pdf/",cfg_name,)
    output_path = general.mk_outpath("out_qusi-pdf", cfg_name, cfg_list )
# mk_outpath


    # >>>>>>>>>
    xml_general.begin_chroma("Calculate 2 point and 3 piont correlator for pion quasi-PDFs.")
    prop_type = "prop_normal"
    prop_path =general.mk_outpath( "./out_prpgt/",prop_type,cfg_name,str(cfg_list) )
     
    gauge_ID ="default_gauge_field" 
    tsrc = 0

    quark_mass = "-0.2770"
    mom= "000"
    mom_list = "505050"
    clover = "1.160920226"
    precision =  "3e-7"



    if ens ==1:
        mg_layout = "4 4 4 6"
    # prop_cfg10000_PointSource_tsrc71_P000_m-0.2770_single

    
    # 3PT
    def qusi_pdf_t():

        seq_hadron = "Pion"
        seq_type = "pion_1-pion_1"
        seq_prop_save = prop_path + f"seqprop_cfg{cfg_list}_{seq_type}_PointSource_tsrc{tsrc}_tsep{tsep}_P{mom}_m{quark_mass}_single" 
        seq_prop_ID   = seq_prop_save
        seq_src_ID    = f"sqe_src_tsep_{tsep}_{seq_hadron}::{prop_ID}"
        prop.squent_source(seq_hadron,tsep,gauge_ID,sink_smear_prop_ID,seq_src_ID)
        prop.prop_quda(
            quark_mass,clover,mg_layout,precision,gauge_ID,seq_src_ID,
            seq_prop_save,seq_prop_save,save_bl=0
        )
        # xml_general.QIO_read(seq_prop_ID,"LatticePropagator",seq_prop_save)

        file_pdf =  f"{output_path}/Quasi-pdf_{cfg_name}_{seq_type}_cfg{cfg_list}_P{mom}_tsrc{tsrc}_tsep{tsep}_m{quark_mass}_psk.iog"
        contraction.quasi_pdf(link_max=10,link_dir=2,tsrc=0,gamma_F="G5_B_G5",outfile=file_pdf,gauge_ID=gauge_ID,prop_ID = prop_ID,seqprop_ID=seq_prop_ID)
        xml_general.erase(seq_prop_ID)
        xml_general.erase(seq_src_ID)
        return 0
 

    for tsrc in range(72):

        source_ID = f"ID:Piont_source::tsrc::{tsrc}"
        prop_save = prop_path + f"/prop_cfg{cfg_list}_PointSource_tsrc{tsrc}_P{mom}_m{quark_mass}_single" 
        prop_ID = prop_save

        prop.make_piont_source(gauge_ID,source_ID,tsrc,cfg_size)
        prop.prop_quda(
            quark_mass,clover,mg_layout,precision,gauge_ID,source_ID,
            prop_save,prop_save,save_bl=0
        )

        prop1_ID = prop_ID
        prop2_ID = prop_ID

        # pion 100001515
        # nucleon 200505
        
        # 2PT
        # xml_general.QIO_read(prop_ID,"LatticePropagator",prop_save)
        # for hadron_list in ["100001515", "200505"]:
        for hadron_list in ["100001515"]:
            save_core2pt = f"{output_path}/Twopt_{cfg_name}_cfg{cfg_list}_P{mom}_ds{hadron_list}_tsrc{tsrc}_m{quark_mass}_psk.iog"
            contraction.hadron_spec_v2(prop1_ID,prop2_ID, hadron_list, mom_list,cfg_list,save_core2pt)

        sink_smear_prop_ID = prop_ID + "::point_sink_smearing"
        prop.sink_smear(prop_ID,sink_smear_prop_ID,gauge_ID)
        for delT in range(6,37,6):
            # for seq_type in [ "pion_1-pion_1", "NUCL_U_UNPOL_NONREL", "NUCL_D_UNPOL_NONREL"]:
            for seq_type in [ "pion_1-pion_1"]:
                tsep =(tsrc+delT)%72
                qusi_pdf_t()
        xml_general.erase(sink_smear_prop_ID)
        xml_general.erase(prop_ID)
        xml_general.erase(source_ID)


    xml_general.end_chroma(cfg_size,"SZINQIO",gauge_file_path)
    ##<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<,

if __name__ == '__main__':
    main()
