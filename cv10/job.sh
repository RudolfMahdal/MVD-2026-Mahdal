#!/bin/bash
#PBS -N cv10_sentiment
#PBS -l select=1:ncpus=4:mem=32gb:ngpus=1:gpu_mem=16gb:scratch_local=20gb
#PBS -l walltime=01:00:00
#PBS -q gpu
#PBS -j oe

cd $PBS_O_WORKDIR

module add mambaforge
export HF_HOME=$SCRATCHDIR
export HF_DATASETS_CACHE=$SCRATCHDIR
export TORCHDYNAMO_DISABLE=1

/storage/brno2/home/rudolfmahdal/envs/rudolfmahdalmvd/bin/python run_cv10.py