#!/bin/bash
#SBATCH --job-name=gp_parameter_scan_test
#SBATCH --time=1:00:00     # walltime
#SBATCH --cpus-per-task=12  # number of cores
#SBATCH --mem=64G   # memory per 

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/gp_parameter_scan/sem2_init_bolr1/gp_parameter_scan_test_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/gp_parameter_scan/sem2_init_bolr1/gp_parameter_scan_test_%j.err
#SBATCH --mail-user=idev@caltech.edu

source activate gpu_bol_env  # Load any required modules

python /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/evaluate_gps.py     --input_mat /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/numpy_input_arrays/data_mat_sem2_init_bolr1.npy     --output_path /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/gp_parameter_scan/sem2_init_bolr1

    