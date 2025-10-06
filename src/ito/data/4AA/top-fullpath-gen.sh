source /home/sarupria/zajac028/software/load_scripts/load_plumed-2.9.0-rocky8.sh

titles=('AAFS' 'AAKD' 'AAKQ' 'AAMR')
# title=AADY

length=${#titles[@]}

for ((i=0;i<$length;i++))
do
title=${titles[$i]}

# minimal mdp just to let grompp run
# printf "integrator = md\n" > dummy.mdp

gmx_mpi pdb2gmx -f $title/$title.pdb -o $title/$title.gro -p $title/$title-nowater.top \
	-i $title/$title.itp -ignh <<-EOF
6
1
EOF

gmx_mpi grompp \
  -f dummy.mdp \
  -p $title/$title-nowater.top \
  -c $title/$title-box.gro \
  -pp $title/$title-pre.top \
  -po $title/$title-pre.mdp \
  -maxwarn 1

done