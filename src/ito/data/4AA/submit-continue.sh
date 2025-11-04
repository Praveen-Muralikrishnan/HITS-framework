#!/bin/bash -l
#SBATCH -N 1
#SBATCH --ntasks-per-node=64
#SBATCH -t 23:59:58
#SBATCH --job-name=AADY-r3
#SBATCH -e stderr-name
#SBATCH -o stdout-name
#SBATCH  --gres=gpu:a40:1
#SBATCH  -p preempt-gpu
#SBATCH --requeue
#SBATCH --mem=50g
#SBATCH --mail-type=ALL
#SBATCH --mail-user=mural101@umn.edu

line=AADY
run=3

source /home/sarupria/zajac028/software/load_scripts/load_plumed-2.9.0-rocky8.sh

mpirun -np 3 gmx_mpi mdrun -s $line/run$run/npt-prod.tpr -cpi $line/run$run/npt-prod.cpt -x $line/run$run/npt-prod.xtc -deffnm $line/run$run/npt-prod -ntomp 8 -npme 1
