source /home/sarupria/zajac028/software/load_scripts/load_plumed-2.9.0-rocky8.sh

# gmx_mpi make_ndx -f npt-equil.gro -o index-rigid.ndx << EOF
# EOF

# gmx_mpi genrestr -f npt-equil.gro -n index-rigid.ndx -o ../posre.itp -fc 1000 1000 1000 << EOF
# 2
# EOF

mpirun -np 1 gmx_mpi grompp -f ../../mdp/npt-prod-rigid.mdp \
	-c npt-equil.gro -r npt-equil.gro \
	-p ../AADY.top \
	-po npt-prod-mdout.mdp -o npt-prod.tpr

mpirun -np 3 gmx_mpi mdrun -s npt-prod.tpr -deffnm npt-prod -ntomp 8 -npme 1

gmx_mpi trjconv -s npt-prod.tpr -f npt-prod.xtc -o npt-prod-centered.pdb -center -pbc mol -dump 0 << EOF
1
0
EOF

gmx_mpi trjconv -s npt-prod.tpr -f npt-prod.xtc -o npt-prod-centered.xtc -center -pbc mol << EOF
1
0
EOF

## Non-rigid production test
# mpirun -np 1 gmx_mpi grompp -f ../../mdp/npt-prod-nonrigid.mdp \
# 	-c npt-equil.gro -r npt-equil.gro \
# 	-p ../AADY.top \
# 	-po npt-prod-nonrigid-mdout.mdp -o npt-prod-nonrigid.tpr

# mpirun -np 3 gmx_mpi mdrun -s npt-prod-nonrigid.tpr -deffnm npt-prod-nonrigid -ntomp 8 -npme 1
