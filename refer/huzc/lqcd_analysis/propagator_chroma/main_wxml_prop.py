import include.include_general as general
import include.wrt_xml.xml_general as xml_general
import include.wrt_xml.contraction as contraction
import include.wrt_xml.propagator as prop

import numpy
import os
import sys



def main():
    import include.clover.include_information_clover as inf_clover
    ens  = int(sys.argv[1])
    cfg  = int(sys.argv[2]) 
    output_pref = str(sys.argv[3])
    # output_pref = "./output/"
    # ens  = 1
    # cfg  = 10000

    ens_clover  = inf_clover.Information_clover()
    cfg_name    = ens_clover.setup["cfg_name"][ens]
    cfg_bfn_arr = ens_clover.setup["cfg_bfn_arr"][ens]
    cfg_size    = [int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nx'][ens]),int(ens_clover.setup['nt'][ens])]
    gauge_id = "default_gauge_field"
    quark_mass = "-0.2770"
    clover = "1.160920226"

    output_path = general.mk_outpath(output_pref,cfg_name,"propapator")
    mom = "000"

    if ens ==1:
        mg_layout = "4 4 4 6"

    xml_general.begin_chroma("The xml is used to calculate propagator")

    def prop_point_tsrc(tsrc):
        source_ID = f"ID:Piont_source::tsrc::{tsrc}"
        prop_save = f"{output_path}/prop_cfg{cfg}_PointSource_tsrc{tsrc}_P{mom}_m{quark_mass}_single"
        prop_ID = prop_save
        # if not os.path.exists(prop_save):
        prop.make_piont_source(gauge_id,source_ID,tsrc,cfg_size)
        precision =  "3e-7"
        prop.prop_quda(
                quark_mass,clover,mg_layout,precision,gauge_id,source_ID,
                prop_save,prop_save,save_bl=1
        )

        return prop_ID,source_ID

    for tsrc in range(72):
        prop_ID,source_ID = prop_point_tsrc(tsrc)
        xml_general.erase(prop_ID)
        xml_general.erase(source_ID)



    gauge_type = "SZINQIO"
    gauge_file = "/public/home/huzhch/data/public_cfg/beta6.20_mu-0.2770_ms-0.2400_L24x72/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_10000.lime"
    xml_general.end_chroma(cfg_size,gauge_type,gauge_file)


if __name__ == '__main__':
    main()
