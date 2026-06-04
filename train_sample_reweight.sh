bilby_dir=/home/christian/glitch_test/pe/outdir_GW200129_065458_no_calib_no_phase
flow_dir=output

python collect_nested_samples.py \
    --bilby-dir $bilby_dir \
    --flow-dir $flow_dir \
    --add-posteriors False

python train_sample.py \
    --bilby-dir $bilby_dir \
    --flow-dir $flow_dir \
    --n-samples 100000 \
        --parameters chirp_mass \
        --parameters mass_ratio \
        --parameters a_1 \
        --parameters a_2 \
        --parameters tilt_1 \
        --parameters tilt_2 \
        --parameters phi_12 \
        --parameters phi_jl \
        --parameters azimuth \
        --parameters zenith \
        --parameters theta_jn \
        --parameters psi \
        --parameters time_jitter \
    --train-kwargs "{learning_rate:1e-4, max_epochs:1000, max_patience:10, batch_size:1024, val_prop:0.1}" \
    --nested-train True \
    --load-flow False \
    --plot True

python reweight.py \
    --bilby-dir $bilby_dir \
    --flow-dir $flow_dir \
    --plot True
