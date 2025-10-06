#!/bin/bash -l
#SBATCH -N 1
#SBATCH --ntasks-per-node=64
#SBATCH -t 23:59:58
#SBATCH --job-name=TITLE-rRUN
#SBATCH -e stderr-name
#SBATCH -o stdout-name
#SBATCH  --gres=gpu:a100:1
#SBATCH  -p a100-4
#SBATCH --mem=50g
#SBATCH --mail-type=ALL
#SBATCH --mail-user=mural101@umn.edu

line=TITLE
run=RUN

source /home/sarupria/zajac028/software/load_scripts/load_plumed-2.9.0-rocky8.sh

mkdir $line/run$run

#Energy minimization
mpirun -np 1 gmx_mpi grompp -f mdp/emin.mdp \
	-c $line/$line-neut.gro \
	-r $line/$line-neut.gro \
	-p $line/$line.top \
	-po $line/$line-emin-mdout.mdp -o $line/run$run/emin.tpr

mpirun -np 8 gmx_mpi mdrun -s $line/run$run/emin.tpr -deffnm $line/run$run/emin -ntomp 8

#NVT Equilibration

mpirun -np 1 gmx_mpi grompp -f mdp/nvt-equil.mdp \
	-c $line/run$run/emin.gro -r $line/run$run/emin.gro \
	-p $line/$line.top \
	-po $line/run$run/nvt-equil-mdout.mdp -o $line/run$run/nvt-equil.tpr

mpirun -np 3 gmx_mpi mdrun -s $line/run$run/nvt-equil.tpr -deffnm $line/run$run/nvt-equil -ntomp 8 -npme 1

#NPT Equilibration

mpirun -np 1 gmx_mpi grompp -f mdp/npt-equil.mdp \
	-c $line/run$run/nvt-equil.gro -r $line/run$run/nvt-equil.gro \
	-p $line/$line.top \
	-po $line/run$run/npt-equil-mdout.mdp -o $line/run$run/npt-equil.tpr

mpirun -np 3 gmx_mpi mdrun -s $line/run$run/npt-equil.tpr -deffnm $line/run$run/npt-equil -ntomp 8 -npme 1

# NPT Production

mpirun -np 1 gmx_mpi grompp -f mdp/npt-prod.mdp \
	-c $line/run$run/npt-equil.gro -r $line/run$run/npt-equil.gro \
	-p $line/$line.top \
	-po $line/run$run/npt-prod-mdout.mdp -o $line/run$run/npt-prod.tpr

mpirun -np 3 gmx_mpi mdrun -s $line/run$run/npt-prod.tpr -deffnm $line/run$run/npt-prod -ntomp 8 -npme 1
