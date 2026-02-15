#!/bin/bash
#
#SBATCH --mail-user=adii@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=p2_m2_cuda_1_256
#SBATCH --output=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2/bash/slurm/out/%j.%N.stdout
#SBATCH --error=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2/bash/slurm/out/%j.%N.stderr
#SBATCH --chdir=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2
#SBATCH --account=mpcs51087
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=20:00

module load gcc
module load cuda


echo "Compiling Cuda version..."
nvcc -O3 -arch=compute_70 --ptxas-options=-v -o test_cuda src/test.cu -lm

if [ $? -ne 0 ]; then
    echo "Build FAILED! Exiting."
    exit 1
fi
echo "Build successful."

echo "Running Cuda raytrace"
./test_cuda
echo "Finished run."
