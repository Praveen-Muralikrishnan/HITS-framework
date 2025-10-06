source /home/sarupria/zajac028/software/load_scripts/load_plumed-2.9.0-rocky8.sh

# titles=('AAFS' 'AAKD' 'AAKQ' 'AAMR')
titles=('AADY')
runs=3
length=${#titles[@]}
run=4

for ((i=0;i<$length;i++))
do
title=${titles[$i]}
# conc=${concentrations[$i]}

# for ((run=1;run<=$runs;run++))
# do

gmx_mpi trjconv -f $title/run$run/npt-prod.xtc -s $title/run$run/npt-prod.tpr -center -pbc mol -ur compact -o $title/npt-prod-nowater-run$run.xtc << EOF
1
1
EOF

gmx_mpi trjconv -f $title/run$run/npt-prod.xtc -s $title/run$run/npt-prod.tpr -center -pbc mol -ur compact -o $title/npt-prod-nowater-heavyonly-run$run.xtc << EOF
2
2
EOF

# Single PDB snapshot with only heavy atoms (at 0 ps, you can change -dump time)
gmx_mpi trjconv -f $title/run$run/npt-prod.xtc -s $title/run$run/npt-prod.tpr -center -pbc mol -ur compact -o $title/npt-prod-nowater-heavyonly-run$run.pdb -dump 0 << EOF
2
2
EOF

# done
done