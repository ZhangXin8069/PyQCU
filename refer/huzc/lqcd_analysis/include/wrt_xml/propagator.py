
import numpy
import os
import sys
import include.wrt_xml.xml_general as xml_general





# def prop_
def prop_quda(
        quark_mass,clover,
        mg_layout,precision,
        gauge_id,source_id,
        prop_id, prop_save,
        save_bl
    ):
    prop_ex = os.path.exists(prop_save)


    def print_str():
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
                        <invType>QUDA_MULTIGRID_CLOVER_INVERTER_v2</invType>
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
                            <NullVectors>24</NullVectors>
                            <GenerateNullspace>true</GenerateNullspace>
                            <GenerateAllLevels>true</GenerateAllLevels>
                            <CheckMultigridSetup>true</CheckMultigridSetup>
                            <CycleType>MG_RECURSIVE</CycleType>
                            <Pre-SmootherApplications>0</Pre-SmootherApplications>
                            <Post-SmootherApplications>8</Post-SmootherApplications>
                            <SchwarzType>ADDITIVE_SCHWARZ</SchwarzType>
                            <Blocking>
                                <elem>{mg_layout}</elem>    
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
                        <RsdToleranceFactor>10</RsdToleranceFactor>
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

    if ( not prop_ex ):
        print_str()
        if ( save_bl ):
            xml_general.QIO_save(ob_id=f"{prop_id}",file_type="LatticePropagatorF",outfile_name=prop_save) 
    else:
        xml_general.QIO_read(prop_id,"LatticePropagatorF",prop_save)
    return 0 



def make_source(source_id,gauge_id,tsr_vc,p_vc,wvf_param,wvfIntPar):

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
                    <tA>{int(tsr_vc.split()[3])} {int(tsr_vc.split()[3])}</tA>
                    <factorA>0.0</factorA>
                    <propA>sh_source_dummy</propA>
                    <tB>{int(tsr_vc.split()[3])} {int(tsr_vc.split()[3])}</tB>
                    <factorB>1.0</factorB>
                    <propB>sh_source_ori</propB>
                    <propApB>{source_id}</propApB>
                </NamedObject>
            </elem>
            
        """)



def make_piont_source(gauge_id,source_id,tsrc,cfg_size):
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
                        <t_srce>0 0 0 {tsrc}</t_srce>
                        <grid>{cfg_size[0]} {cfg_size[1]} {cfg_size[2]} {cfg_size[3]}</grid>
                        <ini_mom>0 0 0 0</ini_mom>
                        <SmearingParam>
                            <wvf_kind>MOM_GAUSSIAN</wvf_kind>
                            <wvf_param>1</wvf_param>
                            <wvfIntPar>1</wvfIntPar>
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
                        <t_srce>0 0 0 {tsrc}</t_srce>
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
                    <tA>0 0</tA>
                    <factorA>0.0</factorA>
                    <propA>sh_source_dummy</propA>
                    <tB>{tsrc} {tsrc}</tB>
                    <factorB>1.0</factorB>
                    <propB>sh_source_ori</propB>
                    <propApB>{source_id}</propApB>
                </NamedObject>
            </elem>

            <elem>
                <Name>ERASE_NAMED_OBJECT</Name>
                <Frequency>1</Frequency>
                <NamedObject>
                    <object_id>sh_source_dummy</object_id>
                </NamedObject>
            </elem>

            <elem>
                <Name>ERASE_NAMED_OBJECT</Name>
                <Frequency>1</Frequency>
                <NamedObject>
                    <object_id>sh_source_ori</object_id>
                </NamedObject>
            </elem>
        """)
    return 0
 

def squent_source(hadron,tsep,gauge_ID,prop_ID,sq_src_ID):
    if hadron == "Pion":
        gam_class = "pion_1-pion_1"
    elif hadron == "Nucleon":
        gam_class = "NUCL_U_UNPOL_NONREL"
    else:
        raise ValueError
    print(f"""

        <elem>
            <Name>SEQSOURCE_FAST</Name>
            <SmearedProps>true</SmearedProps>
            <multi_tSinks>{tsep}</multi_tSinks>
            <Frequency>1</Frequency>
            <Param>
                <version>2</version>
                <SeqSource>
                    <version>1</version>
                    <SeqSourceType>{gam_class}</SeqSourceType>
                    <j_decay>3</j_decay>
                    <t_sink>0</t_sink>
                    <sink_mom>0 0 0</sink_mom>
                </SeqSource>
            </Param>
            <PropSink>
                <version>5</version>
                <Sink>
                    <version>1</version>
                    <SinkType>POINT_SINK</SinkType>
                    <j_decay>3</j_decay>
                </Sink>
            </PropSink>
            <NamedObject>
                <prop_ids>
                    <elem>{prop_ID}</elem>
                </prop_ids>
                <seqsource_id>
                    <elem>{sq_src_ID}</elem>
                </seqsource_id>
                <gauge_id>{gauge_ID}</gauge_id>
            </NamedObject>
        </elem>

    """)

    return 0



def sink_smear(prop_ID,new_ID,gauge_ID):
    
    print(f"""

        <elem>
            <Name>SINK_SMEAR</Name>
            <Frequency>1</Frequency>
            <Param>
                <version>5</version>
                <Sink>
                    <version>1</version>
                    <SinkType>POINT_SINK</SinkType>
                    <j_decay>3</j_decay>
                </Sink>
            </Param>
            <NamedObject>
                <gauge_id>{gauge_ID}</gauge_id>
                <prop_id>{prop_ID}</prop_id>
                <smeared_prop_id>{new_ID}</smeared_prop_id>
            </NamedObject>
        </elem>

    """)
    return 0


