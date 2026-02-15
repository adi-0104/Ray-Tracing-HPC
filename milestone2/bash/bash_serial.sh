#!/bin/bash
#
#SBATCH --mail-user=adii@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=hpc_p2_milestone_2_serial
#SBATCH --output=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2/bash/slurm/out/%j.%N.stdout
#SBATCH --error=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2/bash/slurm/out/%j.%N.stderr
#SBATCH --chdir=/home/adii/HPC/project-2-winter-2026-adi-0104/milestone2
#SBATCH --account=mpcs51087
#SBATCH --partition=caslake
#SBATCH --ntasks-per-node=1  # number of tasks per node
#SBATCH --cpus-per-task=1    # number of CPU cores per task
#SBATCH --time=10:00


# --- Build ---
echo "Compiling serial version..."
gcc -O3 -march=native -ffast-math -o raytrace_serial src/raytrace_serial.c -lm

# Check if build was successful
if [ $? -ne 0 ]; then
    echo "Build FAILED! Exiting."
    exit 1
fi
echo "Build successful."

echo "Running serial test"
./raytrace_serial
echo "finished run."