source /home/sarupria/zajac028/software/load_scripts/load_plumed-2.9.0-rocky8.sh

file="seq-short.txt"
# path='/panfs/jay/groups/21/sarupria/mural101/aced-proposal/automated-sim-gen'
path='/scratch.global/mural101/E3-Tensor-Interpolants/src/ito/data/4AA'

while IFS= read -r line; do
#line=YVD
pdb_file_path="$line/$line.pdb"
if [ -f "$pdb_file_path" ]; then
    echo "$pdb_file_path exists. Prcoeeding with the next steps..."
else
    echo "$pdb_file_path not found. Downloading..."
    mkdir -p $line
    pygen-structures $line -o $line/$line
fi

gmx_mpi pdb2gmx -f $line/$line.pdb -o $line/$line.gro -p $line/$line.top \
	-i $line/$line.itp -ignh <<-EOF
6
1
EOF

cp $line/$line.top $line/$line-nowater.top

# gmx_mpi editconf -f $line/$line.gro -o $line/$line-box.gro -c -d 1.5 -bt cubic

# gmx_mpi solvate -cp $line/$line-box.gro -cs spc216.gro -o $line/$line-solv.gro -p $line/$line.top

# # sed -i "s|./charmm36-jul2022.ff|$path/charmm36-jul2022.ff|g" "$line/$line.top"

# gmx_mpi grompp -f mdp/ions.mdp -c $line/$line-solv.gro -r $line/$line-solv.gro -p $line/$line.top -o $line/$line-ions.tpr

# gmx_mpi genion -s $line/$line-ions.tpr -p $line/$line.top -o $line/$line-neut.gro -nname CL -pname NA -neutral -rmin 0.5 <<-EOF
# SOL
# EOF

# sed "s|XXXX|$line|g" submit.sh > submit-$line.sh
# #source submit-$line.sh
# sbatch submit-$line.sh
# rm submit-$line.sh

done < "$file"