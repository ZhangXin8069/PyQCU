import sys
import numpy
import gvar
import include.clover.include_information_clover as clover
import include.quark_mass.include_err4z as err4z
import include.include_object
import pickle
def main():
    ##read xml file--------------------------------------------------------------------------------
    # import  xml.dom.minidom as xmldom
    import include.include_xmlread
    xml_path = sys.argv[1]
    xml_info = include.include_xmlread.Xmltable()
    xml_info.ini_path(xml_path)
    print("xml table --------------------------------------")
    xml_info.print_element()
    xml_info.element_to_dir()
    xml_info.dir_split()
    print("xml dirction--------------------------------")
    for keys in list(xml_info.dir.keys()):
        print("{:^15}".format(keys),":",xml_info.dir[keys])
    print("End xml dirction--------------------------------")

    ##----------------------------------------------------------------------------------------------------
    ##infomation of CLQCD---------------------------------------------------------------------------------
    clover_info = clover.Information_clover()
    alattice = err4z.lattice_bootstrp(nB=4000,read=1,write=0)
    z = err4z.zc_bootstrp(re_type="RI-MOM",nB=4000,err_match={'p':1,'np':1},read=1,write=0)
    # print(statistics(z["za"][0,:]))

    ##----------------------------------------------------------------------------------------------------
    chipt_data_list = [[include.include_object.Chipt_mq_data()  for i in range(len(xml_info.dir['particle']))] for j in range(len(xml_info.dir['ens']))]
    table_list = [[Output_table() for i in range(len(xml_info.dir['particle']))] for j in range(len(xml_info.dir['ens']))]
    print(xml_info.dir['hardron'])
    if (xml_info.dir['hardron']=="Pion"):

        num_ens = -1
        for No_ens in range( len(xml_info.dir['ens']) ):        
            num_ens = num_ens+1

            num_mass = -1
            for p in [ int(a) for a in xml_info.dir['particle']]:
                num_mass = num_mass+1
                # print(f"{xml_info.dir['data_path'][0]}/chipt_{clover_info.setup['cfg_name'][int(xml_info.dir['ens'][No_ens])]}/chiptdata_m{clover_info.val_mass_arr[ int(xml_info.dir['ens'][No_ens])][p]}.pickle")
                chipt_data_list[num_ens][num_mass] = pickle.load(
                    open(f"{xml_info.dir['data_path']}/chipt_{clover_info.setup['cfg_name'][int(xml_info.dir['ens'][No_ens])]}/chiptdata_m{clover_info.val_mass_arr[ int(xml_info.dir['ens'][No_ens])][p]}.pickle","rb")
                )
                # print(f"{xml_info.dir['data_path'][0]}/chipt_{clover_info.setup['cfg_name'][int(xml_info.dir['ens'][No_ens])]}/chiptdata_m{mk_arr[p]}.pickle")
                table_list[num_ens][num_mass].get_chipt_data(
                    chipt_mq_data= chipt_data_list[No_ens][num_mass],
                    a_arr        = alattice[ int(xml_info.dir['ens'][No_ens]), : ],
                    za_arr       = z['za'][  int(xml_info.dir['ens'][No_ens]), : ],
                    zp_arr       = z['zp'][  int(xml_info.dir['ens'][No_ens]), : ]
                )
    elif (xml_info.dir['hardron']=="Kaon"):
        mk_arr = ["00","01","02",
                  "10","11","12",
                  "20","21","22"]
        # print("huzhch")
        num_ens = -1
        for No_ens in range( len(xml_info.dir['ens']) ):        
            num_ens = num_ens+1

            num_mass = -1
            for p in [ int(a) for a in xml_info.dir['particle']]:
                num_mass = num_mass+1
                # print(p)
                chipt_data_list[num_ens][num_mass] = pickle.load(
                    open(f"{xml_info.dir['data_path']}/chipt_{clover_info.setup['cfg_name'][int(xml_info.dir['ens'][No_ens])]}/chiptdata_m{mk_arr[p]}.pickle","rb")
                )
                
                # print(chipt_data_list[No_ens][p].m_quark)
                table_list[num_ens][num_mass].get_chipt_data(
                    chipt_mq_data= chipt_data_list[num_ens][num_mass],
                    a_arr        = alattice[ int(xml_info.dir['ens'][No_ens]), : ],
                    za_arr       = z['za'][  int(xml_info.dir['ens'][No_ens]), : ],
                    zp_arr       = z['zp'][  int(xml_info.dir['ens'][No_ens]), : ]
                )
    else:
        print(f"there is no {xml_info.dir['hardron']} case, please check.")
        raise ValueError
    # chipt_data_list = [[include.include_object.Chipt_mq_data()  for i in range(len(xml_info.dir['particle']))] for j in range(len(xml_info.dir['ens']))]
    #############
    # To danjun #
    #############                                                                                              
    # data = {
    #         'mpi':  numpy.array([[0.0]*4000]*33),
    #         'mqv' : numpy.array([[0.0]*4000]*33),
    #         'mqs' : numpy.array([[0.0]*4000]*33),
    #         'fpi':  numpy.array([[0.0]*4000]*33),
    #         'a'  :  numpy.array([[0.0]*4000]*33),
    #         'za' :  numpy.array([[1.0]*4000]*33),
    #         'zp' :  numpy.array([[1.0]*4000]*33)
    # }
    # data['cfg_name'] = []
    

    # print(chipt_data_list)
    # sea_loc_l = numpy.array([0,0,1,0,0,0,0,1,0,0,0])
    # print(chipt_data_list[0][0].m_pi)


    # for ens in range( len(xml_info.dir['ens']) ):        
    #     for p in range(3):
    #         data['cfg_name'].append(clover_info.setup['cfg_name'][ens])
    #         data['mpi'][3*ens+p,:] =  chipt_data_list[ens][p].m_pi
    #         data['mqv'][3*ens+p,:] =  chipt_data_list[ens][p].m_quark
    #         data['mqs'][3*ens+p,:] =  chipt_data_list[ens][sea_loc_l[ens]].m_quark
    #         data['fpi'][3*ens+p,:] =  chipt_data_list[ens][p].f_pi
    #         data['a'][3*ens+p,:]   =  alattice[ens,:]
    #         data['za'][3*ens+p,:]  =  z['za'][ens,:]
    #         data['zp'][3*ens+p,:]  =  z['zp'][ens,:]
    # pickle.dump(data,open(f"./gather/data_{xml_info.dir['hardron'][0]}.pickle","wb"))
     #############
    # To danjun #
    #############                                                                                              
   


    if xml_info.dir['wrt_chidata'] == "True":
        pickle.dump(chipt_data_list,open(f"./gather/chipt_data_list_{xml_info.dir['hardron']}.pickle","wb"))


    print("information of physical from different configration --------------------------------")
    for No_ens in range(len(xml_info.dir['ens'])):
        print(xml_info.dir['ens'][No_ens],'.',clover_info.setup['cfg_name'][int(xml_info.dir['ens'][No_ens])])

        print("{:^20s}".format("m_q:"),end='')
        if (xml_info.dir['hardron']=="Pion"):
            for p in [int(a) for a in xml_info.dir['particle']]:
                print("{:^20s}".format(clover_info.val_mass_arr[ int(xml_info.dir['ens'][No_ens]) ][p]),end='')
            print("\n",end='')

        elif (xml_info.dir['hardron']=="Kaon"):
            for p in [int(a) for a in xml_info.dir['particle']]:
                print("{:^20s}".format(str(mk_arr[p])),end='')
            print("\n",end='')

        print("{:^20s}".format("m_pi(MeV):"),end='')
        for p in range(len([int(a) for a in xml_info.dir['particle']])):
            print("{:^20s}".format(1000*statistics(table_list[No_ens][p].chipt_data_re.m_pi)),end='')
        print("\n",end='')
    
        print("{:^20s}".format("m_q^R(MeV):"),end='')
        for p in range(len([int(a) for a in xml_info.dir['particle']])):
            print("{:^20s}".format(1000*statistics(table_list[No_ens][p].chipt_data_re.m_quark)),end='')
        print("\n",end="")

        print("{:^20s}".format("f_pi^R(MeV):"),end='')
        for p in range(len([int(a) for a in xml_info.dir['particle']])):
            print("{:^20s}".format(1000*statistics(table_list[No_ens][p].chipt_data_re.f_pi)),end='')
        print("\n",end="")

        print("{:^20s}".format("z_wp:"),end='')
        for p in range(len([int(a) for a in xml_info.dir['particle']])):
            print("{:^20s}".format(statistics(table_list[No_ens][p].chipt_data_re.zwp)),end='')
        print("\n",end="")

        print("{:^20s}".format("m_pi^2/m_q(GeV):"),end='')
        for p in range(len([int(a) for a in xml_info.dir['particle']])):
            print("{:^20s}".format(statistics(
                table_list[No_ens][p].chipt_data_re.m_pi**2/table_list[No_ens][p].chipt_data_re.m_quark
                )),
                end='')
        print("\n",end="")
    print("End information of physical from different configration --------------------------------")
    print("")




    table_list_nosyserr = [[Output_table() for i in range(len(xml_info.dir['particle']))] for j in range(len(xml_info.dir['ens']))]
    for No_ens in range( len(xml_info.dir['ens']) ):        
        for p in [ int(a) for a in xml_info.dir['particle']]:
            table_list_nosyserr[No_ens][p].get_chipt_data(
                chipt_mq_data= chipt_data_list[No_ens][p],
                a_arr        = numpy.mean(alattice[ int(xml_info.dir['ens'][No_ens]), : ]),
                za_arr       = numpy.mean(z['za'][  int(xml_info.dir['ens'][No_ens]), : ]),
                zp_arr       = numpy.mean(z['zp'][  int(xml_info.dir['ens'][No_ens]), : ])
            )
    print("information of physical from different configration without system errors--------------------------------")
    for No_ens in range(len(xml_info.dir['ens'])):
        print(xml_info.dir['ens'][No_ens],'.',clover_info.setup['cfg_name'][int(xml_info.dir['ens'][No_ens])])

        print("{:^20s}".format("m_q:"),end='')
        if (xml_info.dir['hardron']=="Pion"):
            for p in [int(a) for a in xml_info.dir['particle']]:
                print("{:^20s}".format(clover_info.val_mass_arr[ int(xml_info.dir['ens'][No_ens]) ][p]),end='')
            print("\n",end='')

        elif (xml_info.dir['hardron']=="Kaon"):
            for p in [int(a) for a in xml_info.dir['particle']]:
                print("{:^20s}".format(str(mk_arr[p])),end='')
            print("\n",end='')

        if (xml_info.dir['hardron'][0]=="Pion"):
            for p in [int(a) for a in xml_info.dir['particle']]:
                print("{:^20s}".format(clover_info.val_mass_arr[ int(xml_info.dir['ens'][No_ens]) ][p]),end='')
            print("\n",end='')

        elif (xml_info.dir['hardron']=="Kaon"):
            for p in [int(a) for a in xml_info.dir['particle']]:
                print("{:^20s}".format(str(mk_arr[p])),end='')
            print("\n",end='')

        print("{:^20s}".format("m_pi(MeV):"),end='')
        for p in [int(a) for a in xml_info.dir['particle']]:
            print("{:^20s}".format(1000*statistics(table_list_nosyserr[No_ens][p].chipt_data_re.m_pi)),end='')
        print("\n",end='')
    
        print("{:^20s}".format("m_q^R(MeV):"),end='')
        for p in [int(a) for a in xml_info.dir['particle']]:
            print("{:^20s}".format(1000*statistics(table_list_nosyserr[No_ens][p].chipt_data_re.m_quark)),end='')
        print("\n",end="")

        print("{:^20s}".format("f_pi^R(MeV):"),end='')
        for p in [int(a) for a in xml_info.dir['particle']]:
            print("{:^20s}".format(1000*statistics(table_list_nosyserr[No_ens][p].chipt_data_re.f_pi)),end='')
        print("\n",end="")

        print("{:^20s}".format("z_wp:"),end='')
        for p in [int(a) for a in xml_info.dir['particle']]:
            print("{:^20s}".format(statistics(table_list_nosyserr[No_ens][p].chipt_data_re.zwp)),end='')
        print("\n",end="")

        print("{:^20s}".format("m_pi^2/m_q(GeV):"),end='')
        for p in [int(a) for a in xml_info.dir['particle']]:
            print("{:^20s}".format(statistics(
                table_list_nosyserr[No_ens][p].chipt_data_re.m_pi**2/table_list_nosyserr[No_ens][p].chipt_data_re.m_quark
                )),
                end='')
        print("\n",end="")
    print("End information of physical from different configration without system errors--------------------------------")
    print("")












class Output_table:
    # def _ini_(self):
    #     self.m_pi      = 0
    #     self.m_quark   = 0
    #     self.f_pi      = 0
    #     self.zwp       = 0
    #     self.nb        = 0

    #     return 0
    def get_chipt_data(self,chipt_mq_data,a_arr,za_arr,zp_arr):
        fm2GeV = 0.1973     #GeVxfm
        # print(statistics(za_arr))
        self.chipt_data_bare = chipt_mq_data
        self.chipt_data_re   = include.include_object.Chipt_mq_data()
        self.chipt_data_re.initail(
            data_m_pi   = self.chipt_data_bare.m_pi*(fm2GeV/a_arr),
            data_m_quark= self.chipt_data_bare.m_quark*(za_arr/zp_arr)*(fm2GeV/a_arr),
            # data_m_quark= self.chipt_data_bare.m_quark*(fm2GeV/a_arr),
            data_f_pi   = self.chipt_data_bare.f_pi*(za_arr)*(fm2GeV/a_arr),
            # data_f_pi   = self.chipt_data_bare.f_pi*(fm2GeV/a_arr),
            data_zwp    = self.chipt_data_bare.zwp,
        )



def statistics(arr_1D):
    return gvar.gvar(numpy.mean(arr_1D),numpy.std(arr_1D))
if __name__ == '__main__':
    main()
