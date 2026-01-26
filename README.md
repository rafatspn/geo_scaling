# Steps to run experimts

## Experiment 1 steps

1. Execute manifest.sh file located in slurm folder
2. Execute run.sh for following Pythia models and revision checkpoints
    * Models
        - MODEL_ID="EleutherAI/pythia-70m-deduped"
        - MODEL_ID="EleutherAI/pythia-410m-deduped"
        - MODEL_ID="EleutherAI/pythia-1.4b-deduped"       
        - MODEL_ID="EleutherAI/pythia-2.8b-deduped"       
        - MODEL_ID="EleutherAI/pythia-6.9b-deduped"             
    * Checkpoints
        - REVISION="step0"
        - REVISION="step128"
        - REVISION="step512"
        - REVISION="step1000"
        - REVISION="step5000"
        - REVISION="step10000"
        - REVISION="step20000"
        - REVISION="step40000"
        - REVISION="step80000"
        - REVISION="step143000" 