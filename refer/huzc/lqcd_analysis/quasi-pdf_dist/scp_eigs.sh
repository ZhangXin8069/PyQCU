#!/bash/bin/

# cfg_name="beta6.20_mu-0.2770_ms-0.2400_L24x72"
cfg_name="beta6.41_mu-0.2295_ms-0.2050_L48x96"
list_file="./list_folder/${cfg_name}.list_scp"
cfg_list=$(cat $list_file)

for ic in $cfg_list
do

   echo $ic
   eig_folder="./input/eigensystem/${cfg_name}/${ic}"
   tag_path="/public/home/huzhch/data/distillation/eigensystem/${cfg_name}/"
   echo "${eig_folder} >> ${tag_path}"
   scp -r $eig_folder Kunshan:$tag_path/

   peram_folder="./input/perambulators/${cfg_name}/light/${ic}"
   tag_path="/public/home/huzhch/data/distillation/perambulators/${cfg_name}/light/"
   echo "${peram_folder} >> ${tag_path}"
   scp -r $peram_folder Kunshan:$tag_path/

done
