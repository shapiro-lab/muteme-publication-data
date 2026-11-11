#!/bin/bash
#SBATCH --job-name=xgbrf_parameter_scan_std2_init_bolr1
#SBATCH --time=1-00:00:00     # walltime
#SBATCH --cpus-per-task=12  # number of cores
#SBATCH --mem=64G   # memory per 

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/xgbrf_parameter_scan/std2_init_bolr1/xgbrf_parameter_scan_std2_init_bolr1_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/xgbrf_parameter_scan/std2_init_bolr1/xgbrf_parameter_scan_std2_init_bolr1_%j.err
#SBATCH --mail-user=idev@caltech.edu

source activate gpu_bol_env  # Load any required modules

python /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/evaluate_xgbrf.py     --input_mat /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/numpy_input_arrays/data_mat_std2_init_bolr1.npy     --output_path /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20260830_Stoich_Mutants_Bol_Init/xgbrf_parameter_scan/std2_init_bolr1     --try_sets 250

    