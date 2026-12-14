#!/bin/bash
#SBATCH --job-name=gpu_energy
#SBATCH --account=bcs@h100
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100           # Spécifie que vous souhaitez un GPU A100
#SBATCH --time=00:30:00
#SBATCH --nodes=4 # nombre de noeud
#SBATCH --ntasks=384   # nombre de noeud
##SBATCH --qos=qos_gpu_h100-dev
##SBATCH --qos=qos_gpu_h100-t3
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH  --output=output_dmd/dmd_mean.log     ##pour 2  nodes 192, pour 4 node 384****pour 8 node 768
#SBATCH --error=output_dmd/dmd_mean.err
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --open-mode=append



##module load arch/a100
#module load miniforge/24.9.0
module load arch/h100               ###supprimer ca aussi
module load anaconda-py3/2024.06
source ~/.bashrc

######export MPICH_RANK_REORDER_DISPLAY=1

###conda init
conda activate new_env
#python3 reconstruction_density_centre.py
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# Exécution avec mpirun                               
mpirun --bind-to core --map-by core -np 384 python3   main_parallel_baker_khi_io.py

