#!/bin/bash -l
#SBATCH -N 1
#SBATCH --ntasks-per-node=64
#SBATCH -t 11:59:58
#SBATCH --job-name=AAMR-AAKD
#SBATCH -e stderr-name
#SBATCH -o stdout-name
#SBATCH  --gres=gpu:a100:1
#SBATCH  -p msigpu
#SBATCH --mem=50g
#SBATCH --mail-type=ALL
#SBATCH --mail-user=mural101@umn.edu

# >>> conda initialize >>>
# !! Contents within this block are managed by 'conda init' !!
__conda_setup="$('/common/software/install/migrated/anaconda/python3-2020.07-mamba/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/common/software/install/migrated/anaconda/python3-2020.07-mamba/etc/profile.d/conda.sh" ]; then
        . "/common/software/install/migrated/anaconda/python3-2020.07-mamba/etc/profile.d/conda.sh"
    else
        export PATH="/common/software/install/migrated/anaconda/python3-2020.07-mamba/bin:$PATH"
    fi
fi
unset __conda_setup
# <<< conda initialize <<<

conda activate aced

python3 batch_experiments/train_AAMR_from_AAKD.py
