#!/bin/bash
#
#SBATCH --mail-user=adii@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=p2_m2_openmp_16
#SBATCH --output=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2/bash/slurm/out/%j.%N.stdout
#SBATCH --error=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2/bash/slurm/out/%j.%N.stderr
#SBATCH --chdir=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2
#SBATCH --account=mpcs51087
#SBATCH --partition=caslake
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=10:00

module load gcc

export OMP_NUM_THREADS=16

echo "Compiling OpenMP version..."
gcc -O3 -march=native -ffast-math -fopenmp -o raytrace src/raytrace.c -lm

if [ $? -ne 0 ]; then
    echo "Build FAILED! Exiting."
    exit 1
fi
echo "Build successful."

echo "Running OpenMP raytrace with $OMP_NUM_THREADS threads..."
./raytrace

export OMP_NUM_THREADS_2=3
echo "Running OpenMP raytrace with $OMP_NUM_THREADS_2 threads..."
./raytrace
echo "Finished run."
