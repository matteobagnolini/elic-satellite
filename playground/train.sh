work_path=$(dirname $0)
export PYTHONPATH=..:$PYTHONPATH
nohup python train.py -exp train_1 -d /media/SSD2/bagnolini/worldstrat/lr_dataset_l1c --epochs 1000 -lr 1e-4 --lambda 0.05 --patch-size 256 256 --batch-size 56 --test-batch-size 48 --gpu_id 0 & > 0800v2.txt
