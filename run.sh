
source activate t5





python mytrain.py  --do_train --CL VANILLA  --task_type NLG    --test_every_step     --n_epochs 10  --train_batch_size 8 --valid_batch_size 8
python mytrain.py  --do_train --CL L2  --task_type NLG      --test_every_step  --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
python mytrain.py  --do_train --CL GEM  --task_type NLG       --test_every_step   --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
python mytrain.py  --do_train --CL AGEM  --task_type NLG      --test_every_step    --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
python mytrain.py  --do_train --CL EWC  --reg 10  --task_type NLG      --test_every_step  --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
python mytrain.py  --do_train --CL LAMOL  --task_type NLG      --test_every_step    --n_epochs 10 --train_batch_size 8 --valid_batch_size 8  --percentage_LAM0L 0.1
python mytrain.py  --do_train --CL ADAPTER  --task_type NLG     --test_every_step     --n_epochs 10  --train_batch_size 8 --valid_batch_size 8 --test_batch_size 8  
python mytrain.py  --do_train --CL REPLAY  --task_type NLG         --test_every_step  --n_epochs 10 --train_batch_size 2 --valid_batch_size 2 --test_batch_size 2
python mytrain.py  --do_train --CL MULTI  --task_type NLG     --test_every_step     --n_epochs 10  --train_batch_size 8 --valid_batch_size 8
python mytrain_tcl.py  --do_train --CL ADAPTER  --task_type NLG  --test_every_step     --n_epochs 10  --train_batch_size 8 --valid_batch_size 8 --test_batch_size 8 
python mytrain_olora.py  --do_train --CL OLORA  --task_type NLG      --test_every_step   --do_train  --lora_r 8 --lora_alpha 16 --lora_dropout 0.1   --ortho_lambda 0.5 --n_epochs 10 --train_batch_size 8 --valid_batch_size 8 







deepspeed  train_qwen_resume.py \
  --model_type causal \
  --model_checkpoint /public_models/Qwen3-4B \
  --CL GEM \
  --train_batch_size 2 \
  --num_train_epochs 5 \
  --output_dir "runs_NLG/GEM_EPOCH_5" \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt'  \
  --learning_rate 1e-5  \
  --valid_batch_size 2 \
  --test_batch_size 2  






run_one "ADAPTER" deepspeed train_qwen_adapter.py \
  --model_type causal \
  --model_checkpoint /public_models/Qwen3-4B \
  --CL ADAPTER \
  --train_batch_size 6 \
  --num_train_epochs 5 \
  --output_dir "runs_NLG/ADAPTER" \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt'  \
  --learning_rate 1e-5  \
  --valid_batch_size 6 \
  --test_batch_size 6 \
  --adapter_bottleneck 512 

