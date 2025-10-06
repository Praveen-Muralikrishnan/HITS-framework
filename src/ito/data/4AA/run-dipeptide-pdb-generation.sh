source /home/sarupria/zajac028/software/load_scripts/load_plumed-2.9.0-rocky8.sh

file="dipep_seq.txt"
path='/panfs/jay/groups/21/sarupria/mural101/aced-proposal/automated-sim-gen'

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
	-i $line/$line-posre.itp <<-EOF
2
7
EOF

#gmx_mpi solvate -cp $line/$line.gro -cs spc216.gro -o $line/$line-solv.gro -p $line/$line.top -box 5 5 5

sed -i "s|./charmm36-jul2022.ff|../modified-charmm36.ff|g" "$line/$line.top"

#gmx_mpi grompp -f mdp/ions.mdp -c $line/$line-solv.gro -r $line/$line-solv.gro -p $line/$line.top -o $line/$line-ions.tpr

#gmx_mpi genion -s $line/$line-ions.tpr -p $line/$line.top -o $line/$line-neut.gro -nname CL -pname NA -neutral -rmin 0.5 <<-EOF
#SOL
#EOF

#sed "s|XXXX|$line|g" submit.sh > submit-$line.sh
#source submit-$line.sh
#sbatch submit-$line.sh
#rm submit-$line.sh

done < "$file"