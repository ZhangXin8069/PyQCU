import numpy
import os
import sys


# print(sys.argv)
def main():
    import include.include_information_clover as inf_clover
    ens = 3
    cfg_list = 20000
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
    gauge_file_path = f"./cfg_folder/{cfg_name}/{cfg_name}_cfg_{cfg_list}.lime" 
    gauge_field = "coulomb_gauge"

    coulomb_gauge_fix(gauge_id="default_gauge_field",fixed_ens=gauge_field,save_file="not_save")

     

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
    # make_source("source0")
    # cfg        = sys.argv[1] 
    # cfg_num    = sys.argv[2] 
    # cfg_file   = sys.argv[3] 
    # cfg_type   = sys.argv[4] 
    # cfg_size   = sys.argv[5].split()
    # u0         = sys.argv[6]
    # quark_mass = sys.argv[7]
    # mg_layout  = sys.argv[8] 
    # outpath    = sys.argv[9] 
    
    
    # t_end =int(cfg_size[3])
    # mom_max = 4 
     
    # if mom_max ==0:
    #     mom_list = range(0,1)
    # elif mom_max ==1:
    #     mom_list = range(0,2)
    # elif mom_max ==2:
    #     mom_list = range(-1,2)
    # elif mom_max ==3:
    #     mom_list = range(-1,3)
    # elif mom_max ==4:
    #     mom_list = range(-2,3)
    
    
    
    
    # print(f"""<?xml version="1.0" encoding="UTF-8"?>
    # <chroma>
    # <annotation>
    # This program using to calculate the propagators for soft function
    # </annotation>
    # <Param> 
    #     <InlineMeasurements>
    
    
    # """)
    
    # cfg_out=f"./{outpath}/{cfg}_cfg_{cfg_num}_hyp0_gfixed3.scidac"
    # if os.path.exists(cfg_out):
    #     cfg_file = cfg_out    
    #     gauge_id ="default_gauge_field"
    # else:
    #     gauge_id = "coulomb_cfg" 
    #     print(f"""
    
    #          <elem>
    #              <!-- Coulomb gauge fix -->
    #              <Name>COULOMB_GAUGEFIX</Name>
    #              <Frequency>1</Frequency>
    #              <Param>
    #                  <version>1</version>
    #                  <GFAccu>1.0e-6</GFAccu>
    #                  <GFMax>2000</GFMax>
    #                  <OrDo>false</OrDo>
    #                  <OrPara>1.0</OrPara>
    #                  <j_decay>3</j_decay>
    #              </Param>
    #              <NamedObject>
    #                  <gauge_id>default_gauge_field</gauge_id>
    #                  <gfix_id>{gauge_id}</gfix_id>
    #                  <gauge_rot_id>gauge_rot</gauge_rot_id>
    #              </NamedObject>
    #          </elem>
    
    #         <elem>
    #             <annotation>
    #                 Save the Coulomb gauge fixed configuration to the disk
    #             </annotation>
    #             <Name>QIO_WRITE_NAMED_OBJECT</Name>
    #             <Frequency>1</Frequency>
    #             <NamedObject>
    #                 <object_id>coulomb_cfg</object_id>
    #                 <object_type>Multi1dLatticeColorMatrix</object_type>
    #             </NamedObject>
    #             <File>
    #                 <file_name>{cfg_out}</file_name>
    #                 <file_volfmt>SINGLEFILE</file_volfmt>
    #                 <parallel_io>true</parallel_io>
    #             </File>
    #         </elem>
    
    #     """)
    
    # print(f"""
    #          <elem>
    #              <Name>LINK_SMEAR</Name>
    #              <Frequency>1</Frequency>
    #              <Param>
    #                  <version>5</version>
    #                  <LinkSmearingType>HYP_SMEAR</LinkSmearingType>
    #                  <alpha1>0.75</alpha1>
    #                  <alpha2>0.6</alpha2>
    #                  <alpha3>0.3</alpha3>
    #                  <num_smear>1</num_smear>
    #                  <no_smear_dir>-1</no_smear_dir>        
    #                  <BlkMax>100</BlkMax>
    #                  <BlkAccu>1.0e-5</BlkAccu>
    #              </Param>
    #              <NamedObject>
    #                  <gauge_id>{gauge_id}</gauge_id>
    #                  <linksmear_id>APE_gauge_field</linksmear_id>
    #              </NamedObject>
    #          </elem>      
    # """)
    
    # clover= str(float(u0)**(-3))
    # for src_mom in mom_list:
    #     for t_src in range(t_end):
    #         grid = 1
    #         wvfIntPar=0
    #         wvf_param=3
    #         mom_sm = 0
    #         ix = 0
    #         iy = 0
    #         iz = 0
    
    #         prop_file =f"./{outpath}/prop_{cfg_num}_CoulombWall_t{t_src}-n1_P{src_mom}_m{quark_mass}_single"
    #         if os.path.exists(prop_file):
    #             pass
    #         else:
    #             print(f"""
    
    #             <elem>
    #                 <Name>MAKE_SOURCE</Name>
    #                 <Frequency>1</Frequency>
    #                 <Param>
    #                     <version>6</version>
    #                     <Source>
    #                         <version>1</version>
    #                         <SourceType>MOM_GRID_SOURCE</SourceType>
    #                         <j_decay>3</j_decay>
    #                         <t_srce> {ix} {iy} {iz} {t_src}</t_srce>
    #                         <grid>{grid} {grid} {grid} 1</grid>
    #                         <ini_mom>0 0 {src_mom} 0</ini_mom>
    #                         <SmearingParam>
    #                             <wvf_kind>MOM_GAUSSIAN</wvf_kind>
    #                             <wvf_param>{wvf_param}</wvf_param>
    #                             <wvfIntPar>{wvfIntPar}</wvfIntPar>
    #                             <mom>0 0 {mom_sm} 0</mom>
    #                             <no_smear_dir>3</no_smear_dir>
    #                         </SmearingParam>
    #                     </Source>
    #                 </Param>
    #                 <NamedObject>
    #                     <gauge_id>{gauge_id}</gauge_id>
    #                     <source_id>sh_source_ori</source_id>
    #                 </NamedObject>
    #             </elem>
            
    #             <elem>
    #                 <Name>MAKE_SOURCE</Name>
    #                 <Frequency>1</Frequency>
    #                 <Param>
    #                     <version>6</version>
    #                     <Source>
    #                         <version>1</version>
    #                         <SourceType>SHELL_SOURCE</SourceType>
    #                         <j_decay>3</j_decay>
    #                         <t_srce>{ix} {iy} {iz} {t_src} </t_srce>
    #                         <SmearingParam>
    #                             <wvf_kind>GAUGE_INV_GAUSSIAN</wvf_kind>
    #                             <wvf_param>0</wvf_param>
    #                             <wvfIntPar>0</wvfIntPar>
    #                             <mom>0 0 0 0</mom>
    #                             <no_smear_dir>3</no_smear_dir>
    #                         </SmearingParam>
    #                     </Source>
    #                 </Param>
    #                 <NamedObject>
    #                     <gauge_id>{gauge_id}</gauge_id>
    #                     <source_id>sh_source_dummy</source_id>
    #                 </NamedObject>
    #             </elem>
    
    #             <elem>
    #                 <Name>QPROPADD_cohen</Name>
    #                 <Frequency>1</Frequency>
    #                 <NamedObject>
    #                     <j_decay>3</j_decay>
    #                     <tA>{t_src} {t_src}</tA>
    #                     <factorA>0.0</factorA>
    #                     <propA>sh_source_dummy</propA>
    #                     <tB>{t_src} {t_src}</tB>
    #                     <factorB>1.0</factorB>
    #                     <propB>sh_source_ori</propB>
    #                     <propApB>shell_source_t{t_src}_p{src_mom}</propApB>
    #                 </NamedObject>
    #             </elem>
                         
    #             <elem>
    #                 <annotation>
    #                 Delete the quark propagator to save the memory
    #                 </annotation>             
    #                 <Name>ERASE_NAMED_OBJECT</Name>
    #                 <Frequency>1</Frequency>
    #                 <NamedObject>
    #                     <object_id>sh_source_dummy</object_id>
    #                 </NamedObject>
    #             </elem>
    
    #              <elem>
    #                 <annotation>
    #                 Delete the quark propagator to save the memory
    #                 </annotation>             
    #                 <Name>ERASE_NAMED_OBJECT</Name>
    #                 <Frequency>1</Frequency>
    #                 <NamedObject>
    #                     <object_id>sh_source_ori</object_id>
    #                 </NamedObject>
    #             </elem>
    
    
                         
    #              <elem>
    #                 <annotation>
    #                     Generate the quark propagator with different quark masses. 
    #                     mass_mg[0] will be used to determine whether the multigrid algrithim will be used, as it is not efficient for the heavy quark.
    #                 </annotation>          
    #                 <Name>PROPAGATOR</Name>      
    #                 <Frequency>1</Frequency>
    #                 <Param>
    #                     <version>10</version>
    #                     <quarkSpinType>FULL</quarkSpinType>
    #                     <obsvP>true</obsvP>
    #                     <numRetries>1</numRetries>
    #                 <FermionAction>
    #                     <FermAct>CLOVER</FermAct>
    #                     <Mass>{quark_mass}</Mass>
    #                     <clovCoeff>{clover}</clovCoeff>
    #                     <FermState>
    #                     <Name>STOUT_FERM_STATE</Name>
    #                     <rho>0.125</rho>
    #                     <n_smear>1</n_smear>
    #                     <orthog_dir>-1</orthog_dir>
    #                     <FermionBC>
    #                             <FermBC>SIMPLE_FERMBC</FermBC>
    #                             <boundary>1 1 1 -1</boundary>
    #                     </FermionBC>
    #                     </FermState>
    #                 </FermionAction>
    #                 <InvertParam>
    #                     <invType>QUDA_MULTIGRID_CLOVER_INVERTER</invType>
    #                     <MULTIGRIDParams>
    #                         <RelaxationOmegaMG>1.0</RelaxationOmegaMG>
    #                         <RelaxationOmegaOuter>1.0</RelaxationOmegaOuter>
    #                         <CheckMultigridSetup>true</CheckMultigridSetup>
    #                         <Residual>1.0e-1</Residual>
    #                         <MaxIterations>12</MaxIterations>
    #                         <MaxCoarseIterations>200</MaxCoarseIterations>
    #                         <CoarseResidual>0.1</CoarseResidual>
    #                         <Verbosity>false</Verbosity>
    #                         <Precision>SINGLE</Precision>
    #                         <Reconstruct>RECONS_12</Reconstruct>
    #                         <NullVectors>24 24</NullVectors>
    #                         <GenerateNullspace>true</GenerateNullspace>
    #                         <GenerateAllLevels>true</GenerateAllLevels>
    #                         <CheckMultigridSetup>true</CheckMultigridSetup>
    #                         <CycleType>MG_RECURSIVE</CycleType>
    #                         <Pre-SmootherApplications>0 0</Pre-SmootherApplications>
    #                         <Post-SmootherApplications>8 8</Post-SmootherApplications>
    #                         <SchwarzType>ADDITIVE_SCHWARZ</SchwarzType>
    #                         <Blocking>
    #                             <elem>{mg_layout}</elem>    
    #                             <elem>2 2 2 2</elem>
    #                         </Blocking>
    #                     </MULTIGRIDParams>
    #                     <SubspaceID>quda_mg_subspace</SubspaceID>
    #                     <ThresholdCount>2000</ThresholdCount>
    #                 <MaxIter>1000</MaxIter>
    #                 <CloverParams>
    #                     <Mass>{quark_mass}</Mass>
    #                     <clovCoeff>{clover}</clovCoeff>
    #                     <AnisoParam>
    #                         <anisoP>false</anisoP>
    #                         <t_dir>3</t_dir>
    #                         <xi_0>1.0</xi_0>
    #                         <nu>1</nu>
    #                     </AnisoParam>
    #                     <FermionBC>
    #                         <FermBC>SIMPLE_FERMBC</FermBC>
    #                         <boundary>1 1 1 -1</boundary>
    #                     </FermionBC>
    #                 </CloverParams>
    #                 <RsdTarget>3e-6</RsdTarget>
    #                 <Delta>0.1</Delta>
    #                 <RsdToleranceFactor>100</RsdToleranceFactor>
    #                 <AntiPeriodicT>true</AntiPeriodicT>
    #                 <SolverType>GCR</SolverType>
    #                 <Verbose>false</Verbose>
    #                 <AsymmetricLinop>true</AsymmetricLinop>
    #                 <CudaReconstruct>RECONS_12</CudaReconstruct>
    #                 <CudaSloppyPrecision>SINGLE</CudaSloppyPrecision>
    #                 <CudaSloppyReconstruct>RECONS_12</CudaSloppyReconstruct>
    #                 <AutotuneDslash>true</AutotuneDslash>
    #                 </InvertParam>
    #                 </Param>
    #                 <NamedObject>
    #                     <gauge_id>{gauge_id}</gauge_id>
    #                     <source_id>shell_source_t{t_src}_p{src_mom}</source_id>
    #                     <prop_id>prop_t{t_src}_p{src_mom}</prop_id>
    #                 </NamedObject>
    #             </elem>
        
    #              <elem>
    #                 <annotation>
    #                     Write the named object
    #                 </annotation>
    #                 <Name>QIO_WRITE_NAMED_OBJECT</Name>
    #                 <Frequency>1</Frequency>
    #                 <NamedObject>
    #                     <object_id>prop_t{t_src}_p{src_mom}</object_id>
    #                     <object_type>LatticePropagatorF</object_type>
    #                 </NamedObject>
    #                 <File>
    #                     <file_name>{prop_file}</file_name>
    #                     <file_volfmt>SINGLEFILE</file_volfmt>
    #                     <parallel_io>true</parallel_io>
    #                 </File>
    #             </elem>
        
    #             <elem>
    #                 <annotation>
    #                 Delete the quark propagator to save the memory
    #                 </annotation>             
    #                 <Name>ERASE_NAMED_OBJECT</Name>
    #                 <Frequency>1</Frequency>
    #                 <NamedObject>
    #                     <object_id>prop_t{t_src}_p{src_mom}</object_id>
    #                 </NamedObject>
    #             </elem>
    
    
    #             <elem>
    #                 <annotation>
    #                 Delete the quark propagator to save the memory
    #                 </annotation>             
    #                 <Name>ERASE_NAMED_OBJECT</Name>
    #                 <Frequency>1</Frequency>
    #                 <NamedObject>
    #                     <object_id>shell_source_t{t_src}_p{src_mom}</object_id>
    #                 </NamedObject>
    #             </elem>
    
    
    
    
                       
    #             """)
           
                 
    
    # print(f"""
    
    #     </InlineMeasurements>
    #     <nrow>{cfg_size[0]} {cfg_size[0]} {cfg_size[0]} {cfg_size[3]}</nrow>
    # </Param>
    
    #     <Cfg>
    #         <cfg_type>SZINQIO</cfg_type>
    #         <cfg_file>{cfg_file}</cfg_file>
    #         <parallel_io>true</parallel_io>
    #     </Cfg>
    
    # </chroma>
    # """)
    
    
def erase(ob_id):
    print(f"""

        <elem>
            <Name>ERASE_NAMED_OBJECT</Name>
            <Frequency>1</Frequency>
            <NamedObject>
                <object_id>{ob_id}</object_id>
            </NamedObject>
        </elem>

    """)
    return 0

def QIO_save(ob_id,file_type,outfile_name):
    print(f"""

        <elem>
            <annotation>
                Write the named object
            </annotation>
            <Name>QIO_WRITE_NAMED_OBJECT</Name>
            <Frequency>1</Frequency>
            <NamedObject>
                <object_id>{ob_id}</object_id>
                <object_type>{file_type}</object_type>
            </NamedObject>
            <File>
                <file_name>{outfile_name}</file_name>
                <file_volfmt>SINGLEFILE</file_volfmt>
                <parallel_io>true</parallel_io>
            </File>
        </elem>

    """)
    return 0



def QIO_read(ob_id,file_type,input_file):
    print(f"""

            <elem>
                <Name>QIO_READ_NAMED_OBJECT</Name>
                <Frequency>1</Frequency>
                <NamedObject>
                    <object_id>{ob_id}</object_id>
                    <object_type>{file_type}</object_type>
                </NamedObject>
                <File>
                    <file_name>{input_file}</file_name>
                    <parallel_io>true</parallel_io>
                </File>
            </elem>

    """)
    return 0

def coulomb_gauge_fix(gauge_id,fixed_ens,save_file):
    import os

    if ( os.path.exists(save_file) and save_file != "not_save"):
        QIO_read(fixed_ens,"Multi1dLatticeColorMatrix",save_file)
    else:
        print(f"""

         <elem>
             <!-- Coulomb gauge fix -->
             <Name>COULOMB_GAUGEFIX</Name>
             <Frequency>1</Frequency>
             <Param>
                 <version>1</version>
                 <GFAccu>1.0e-6</GFAccu>
                 <GFMax>2000</GFMax>
                 <OrDo>false</OrDo>
                 <OrPara>1.0</OrPara>
                 <j_decay>3</j_decay>
             </Param>
             <NamedObject>
                 <gauge_id>{gauge_id}</gauge_id>
                 <gfix_id>{fixed_ens}</gfix_id>
                 <gauge_rot_id>gauge_rot</gauge_rot_id>
             </NamedObject>
         </elem>

        """)
        if (save_file != "not_save"):
            QIO_save(ob_id="fixed_ens",file_type="Multi1dLatticeColorMatrix",outfile_name=save_file) 
    
    return 0


def make_source(source_id,gauge_id,tsr_vc,p_vc,wvf_param,wvfIntPat):
    print(f"""

            <elem>
                <Name>MAKE_SOURCE</Name>
                <Frequency>1</Frequency>
                <Param>
                    <version>6</version>
                    <Source>
                        <version>1</version>
                        <SourceType>MOM_GRID_SOURCE</SourceType>
                        <j_decay>3</j_decay>
                        <t_srce>{tsr_vc}</t_srce>
                        <grid>1 1 1 1</grid>
                        <ini_mom>{p_vc}</ini_mom>
                        <SmearingParam>
                            <wvf_kind>MOM_GAUSSIAN</wvf_kind>
                            <wvf_param>{wvf_param}</wvf_param>
                            <wvfIntPar>{wvfIntPar}</wvfIntPar>
                            <mom>0 0 0 0</mom>
                            <no_smear_dir>3</no_smear_dir>
                        </SmearingParam>
                    </Source>
                </Param>
                <NamedObject>
                    <gauge_id>{gauge_id}</gauge_id>
                    <source_id>sh_source_ori</source_id>
                </NamedObject>
            </elem>
        
            <elem>
                <Name>MAKE_SOURCE</Name>
                <Frequency>1</Frequency>
                <Param>
                    <version>6</version>
                    <Source>
                        <version>1</version>
                        <SourceType>SHELL_SOURCE</SourceType>
                        <j_decay>3</j_decay>
                        <t_srce>{tsr_vc}</t_srce>
                        <SmearingParam>
                            <wvf_kind>GAUGE_INV_GAUSSIAN</wvf_kind>
                            <wvf_param>0</wvf_param>
                            <wvfIntPar>0</wvfIntPar>
                            <mom>0 0 0 0</mom>
                            <no_smear_dir>3</no_smear_dir>
                        </SmearingParam>
                    </Source>
                </Param>
                <NamedObject>
                    <gauge_id>{gauge_id}</gauge_id>
                    <source_id>sh_source_dummy</source_id>
                </NamedObject>
            </elem>
    
            <elem>
                <Name>QPROPADD_cohen</Name>
                <Frequency>1</Frequency>
                <NamedObject>
                    <j_decay>3</j_decay>
                    <tA>{int(t_src[4])} {int(t_src[4])}</tA>
                    <factorA>0.0</factorA>
                    <propA>sh_source_dummy</propA>
                    <tB>{int(t_src[4])} {int(t_src[4])}</tB>
                    <factorB>1.0</factorB>
                    <propB>sh_source_ori</propB>
                    <propApB>{source_id}</propApB>
                </NamedObject>
            </elem>
            
        """)

    erase(ob_id="sh_source_dummy") 
    erase(ob_id="sh_source_ori") 

def propagator(quark_mass,clover,
               mg_layout,precision,
               gauge_id,source_id,
               prop_id,
               save_file):
    import os
    if ( os.path.exists(save_file) and save_file != "not_save"):
        QIO_read(prop_id,"LatticePropagatorF",save_file)
    else:

        print(f"""

            <elem>
               <annotation>
                   Generate the quark propagator with different quark masses. 
               </annotation>          
               <Name>PROPAGATOR</Name>      
               <Frequency>1</Frequency>
               <Param>
                   <version>10</version>
                   <quarkSpinType>FULL</quarkSpinType>
                   <obsvP>true</obsvP>
                   <numRetries>1</numRetries>
                   <FermionAction>
                       <FermAct>CLOVER</FermAct>
                       <Mass>{quark_mass}</Mass>
                       <clovCoeff>{clover}</clovCoeff>
                       <FermState>
                       <Name>STOUT_FERM_STATE</Name>
                       <rho>0.125</rho>
                       <n_smear>1</n_smear>
                       <orthog_dir>-1</orthog_dir>
                       <FermionBC>
                               <FermBC>SIMPLE_FERMBC</FermBC>
                               <boundary>1 1 1 -1</boundary>
                       </FermionBC>
                       </FermState>
                   </FermionAction>
                       <InvertParam>
                           <invType>QUDA_MULTIGRID_CLOVER_INVERTER</invType>
                           <MULTIGRIDParams>
                               <RelaxationOmegaMG>1.0</RelaxationOmegaMG>
                               <RelaxationOmegaOuter>1.0</RelaxationOmegaOuter>
                               <CheckMultigridSetup>true</CheckMultigridSetup>
                               <Residual>1.0e-1</Residual>
                               <MaxIterations>12</MaxIterations>
                               <MaxCoarseIterations>200</MaxCoarseIterations>
                               <CoarseResidual>0.1</CoarseResidual>
                               <Verbosity>false</Verbosity>
                               <Precision>SINGLE</Precision>
                               <Reconstruct>RECONS_12</Reconstruct>
                               <NullVectors>24 24</NullVectors>
                               <GenerateNullspace>true</GenerateNullspace>
                               <GenerateAllLevels>true</GenerateAllLevels>
                               <CheckMultigridSetup>true</CheckMultigridSetup>
                               <CycleType>MG_RECURSIVE</CycleType>
                               <Pre-SmootherApplications>0 0</Pre-SmootherApplications>
                               <Post-SmootherApplications>8 8</Post-SmootherApplications>
                               <SchwarzType>ADDITIVE_SCHWARZ</SchwarzType>
                               <Blocking>
                                   <elem>{mg_layout}</elem>    
                                   <elem>2 2 2 2</elem>
                               </Blocking>
                           </MULTIGRIDParams>
                           <SubspaceID>quda_mg_subspace</SubspaceID>
                           <ThresholdCount>2000</ThresholdCount>
                       <MaxIter>1000</MaxIter>
                       <CloverParams>
                           <Mass>{quark_mass}</Mass>
                           <clovCoeff>{clover}</clovCoeff>
                           <AnisoParam>
                               <anisoP>false</anisoP>
                               <t_dir>3</t_dir>
                               <xi_0>1.0</xi_0>
                               <nu>1</nu>
                           </AnisoParam>
                           <FermionBC>
                               <FermBC>SIMPLE_FERMBC</FermBC>
                               <boundary>1 1 1 -1</boundary>
                           </FermionBC>
                       </CloverParams>
                       <RsdTarget>{precision}</RsdTarget>
                       <Delta>0.1</Delta>
                       <RsdToleranceFactor>100</RsdToleranceFactor>
                       <AntiPeriodicT>true</AntiPeriodicT>
                       <SolverType>GCR</SolverType>
                       <Verbose>false</Verbose>
                       <AsymmetricLinop>true</AsymmetricLinop>
                       <CudaReconstruct>RECONS_12</CudaReconstruct>
                       <CudaSloppyPrecision>SINGLE</CudaSloppyPrecision>
                       <CudaSloppyReconstruct>RECONS_12</CudaSloppyReconstruct>
                       <AutotuneDslash>true</AutotuneDslash>
                   </InvertParam>
               </Param>
               <NamedObject>
                   <gauge_id>{gauge_id}</gauge_id>
                   <source_id>{source_id}</source_id>
                   <prop_id>{prop_id}</prop_id>
               </NamedObject>
           </elem>

    """)

# LatticePropagatorF
if __name__ == '__main__':
    main()
