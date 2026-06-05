#!/bin/bash
#SBATCH --job-name=mpi_test_3
#SBATCH --time=70:00:00
#SBATCH --qos=long
#SBATCH --partition=visu
#SBATCH --nodes=1
#SBATCH --ntasks=1
##SBATCH --ntasks-per-node=       # 2 GPU par nœud, car ils sont dispo
#SBATCH --cpus-per-task=1
#SBATCH --output=output_mpi/core_1_batch_10.log
#SBATCH --error=output_mpi/core_1_batch_10.err
##SBATCH --exclusive

# Environnement
source ~/.bashrc
source activate my_env

# Threads par tâche
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

# Exécution MPI
#mpirun --bind-to core --map-by core -np 1 python3     main_io_mpi.py       # #covaria
python3 generate_data_randome.py 
~
~
~
~
~
~
~
~
~

