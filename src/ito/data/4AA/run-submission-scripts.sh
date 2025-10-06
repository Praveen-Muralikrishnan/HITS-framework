titles=('AAFS' 'AAKD' 'AAKQ' 'AAMR')
# titles=('AADY')
runs=3
length=${#titles[@]}

for ((i=0;i<$length;i++))
do
title=${titles[$i]}
# conc=${concentrations[$i]}

for ((run=1;run<=$runs;run++))
do
# run=4
# sed s/FULLNAME/$fullname/g submit-pref-int.sh > submit-pref-int-$title-$window-a.sh
# sed s/CONC/$conc/g submit-pref-int-$title-$window-a.sh > submit-pref-int-$title-$window-b.sh 
sed s/TITLE/$title/g submit-a100.sh > submit-c.sh
sed s/RUN/$run/g submit-c.sh > submit-d.sh

# source submit-d.sh
sbatch submit-d.sh
rm submit-c.sh
rm submit-d.sh

# done
done