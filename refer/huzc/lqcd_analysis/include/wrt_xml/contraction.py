import numpy
import os
import sys
import include.wrt_xml.xml_general as xml_general


def hadron_spec_v2(prop1,prop2,hadron_list,mom_list,cfg_list,outfile):

    sksm_prop1 =f"sink_smear-{prop1}" 
    print(f"""
            <elem>
                <Name>SINK_SMEAR</Name>
                <annotation>
                     smooth the propagator.
                </annotation>
                <Frequency>1</Frequency>
                <Param>
                    <version>5</version>
                    <Sink>
                        <version>1</version>
                        <SinkType>POINT_SINK</SinkType>
                        <j_decay>3</j_decay>
                        <Displacement>
                            <version>1</version>
                            <DisplacementType>NONE</DisplacementType>
                        </Displacement>
                    </Sink>
                </Param>
                <NamedObject>
                    <gauge_id>default_gauge_field</gauge_id>
                    <prop_id>{prop1}</prop_id>
                    <smeared_prop_id>{sksm_prop1}</smeared_prop_id>
                </NamedObject>    
            </elem>
    """)
    if prop1==prop2:
        sksm_prop2 = sksm_prop1
    else:
        sksm_prop2 =f"sink_smear-{prop2}" 
        print(f"""
            <elem>
                <Name>SINK_SMEAR</Name>
                <annotation>
                     smooth the propagator.
                </annotation>
                <Frequency>1</Frequency>
                <Param>
                    <version>5</version>
                    <Sink>
                        <version>1</version>
                        <SinkType>POINT_SINK</SinkType>
                        <j_decay>3</j_decay>
                        <Displacement>
                            <version>1</version>
                            <DisplacementType>NONE</DisplacementType>
                        </Displacement>
                    </Sink>
                </Param>
                <NamedObject>
                    <gauge_id>default_gauge_field</gauge_id>
                    <prop_id>{prop2}</prop_id>
                    <smeared_prop_id>{sksm_prop2}</smeared_prop_id>
                </NamedObject> 
            </elem>
    """)
    print(f"""
            <elem>
                <annotation>
                    Compute the hadron spectrum.
                    This version is a clone of the one below, however the xml output is written within the same chroma output file.
                </annotation>
                <Name>HADRON_SPECTRUM_v2</Name>
                <Frequency>1</Frequency>
                <Param>
                    <version>1</version>
                    <hadron_list>{hadron_list}</hadron_list>
                    <mom_list>{mom_list}</mom_list>
                    <prj_type>0</prj_type>
                    <cfg_serial>{cfg_list}</cfg_serial>
                    <avg_equiv_mom>false</avg_equiv_mom>
                    <time_rev>false</time_rev>
                    <translate>false</translate>
                </Param>
                <NamedObject>
                    <gauge_id>default_gauge_field</gauge_id>    
                    <sink_pairs>
                        <elem>
                            <first_id>{sksm_prop1}</first_id>
                            <second_id>{sksm_prop2}</second_id>
                        </elem>
                    </sink_pairs>
                </NamedObject>
                <output>{outfile}</output>
            </elem>
    """)
    
    xml_general.erase(sksm_prop1)
    if not sksm_prop1 == sksm_prop2:
        xml_general.erase(sksm_prop2)
    
    return 0


def quasi_pdf(link_max,link_dir,tsrc,gamma_F,outfile,gauge_ID,prop_ID,seqprop_ID):

    gamma_F = "G5_B_G5"
    print(f"""

        <elem>
            <Name>QUASI_PDF</Name>
            <Frequency>1</Frequency>
            <gpu_flag>false</gpu_flag>
            <link_max>{link_max}</link_max>
            <link_dir>{link_dir}</link_dir>
            <j_decay>3</j_decay>
            <t_src>{tsrc}</t_src>
            <SeqPropG5Format>{gamma_F}</SeqPropG5Format>
            <filename>{outfile}</filename>
            <NamedObject>
                <gauge_id>{gauge_ID}</gauge_id>
                <prop_id>{prop_ID}</prop_id>
                <seqprop_id>{seqprop_ID}</seqprop_id>
            </NamedObject>
        </elem>

    """)

    return 0


def C3pt(gauge_ID,prop_ID,seqprop_ID,outfile):

    print(f"""

        <elem>
            <annotation>
                Compute 3pt.
            </annotation>
            <Name>3PT</Name>
            <Frequency>1</Frequency>
            <NamedObject>
                <gauge_id>{gauge_ID}</gauge_id>
                <prop_id>{prop_ID}</prop_id>
                <seq_prop_id>{seqprop_ID}</seq_prop_id>
            </NamedObject>
            <xml_file>{outfile+".xml"}</xml_file>
            <iog_outfile>{outfile}</iog_outfile>
            <cfg_serial>10000</cfg_serial>
        </elem>

    """)


    return 0



