import numpy
import os
import sys


def begin_chroma(note):
    print(f"""\
<?xml version="1.0"?>
<chroma>
<annotation>
    {note}
</annotation>
<Param> 
    <InlineMeasurements>

    """)
    return 0


def end_chroma(cfg_size,gauge_type,gauge_file):
    print(f"""
    </InlineMeasurements>
    <nrow>{cfg_size[0]} {cfg_size[1]} {cfg_size[2]} {cfg_size[3]}</nrow>
</Param>

<Cfg>
    <cfg_type>{gauge_type}</cfg_type>
    <cfg_file>{gauge_file}</cfg_file>
    <parallel_io>true</parallel_io>
</Cfg>

</chroma>""")
    return 0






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