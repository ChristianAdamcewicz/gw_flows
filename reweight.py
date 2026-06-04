import os

import pickle
from tqdm import tqdm
from glob import glob
import numpy as np
from scipy.special import logsumexp
import matplotlib.pyplot as plt
import matplotlib.lines as plt_lines
from corner import corner
import pandas as pd

import bilby
from bilby_pipe.bilbyargparser import BilbyArgParser
from bilby_pipe.parser import StoreBoolean
from bilby_pipe.utils import convert_string_to_dict

import multiprocessing as mp

### Parser for args ###

parser = BilbyArgParser()
parser.add(
    '--bilby-dir',
    type=str,
    help="Bilby directory with `data`, `result`, and `final_result` sub-directories to read "
         "training and metadata from."
)
parser.add(
    '--flow-dir',
    type=str,
    default='outdir',
    help="Directory to save outputs to."
)
parser.add(
    '--plot',
    action=StoreBoolean,
    default=True,
    help="Whether to plot the loss function, latent space and samples."
)
parser.add(
    '--cpu-count',
    type=int,
    help="Number of cores to use if calculating posterior probabilities."
)

args, _ = parser.parse_known_args()

if args.bilby_dir[-1] == '/':
    args.bilby_dir = args.bilby_dir[:-1]
if args.flow_dir[-1] == '/':
    args.flow_dir = args.flow_dir[:-1]
if not os.path.isdir(args.bilby_dir):
    raise FileNotFoundError(f"Could not find bilby-dir {args.bilby_dir}")

if args.cpu_count is None:
    cpu_count = mp.cpu_count()
else:
    cpu_count = min(args.cpu_count, mp.cpu_count())
print(f"Using {cpu_count} cores ({mp.cpu_count()} available)")

### Useful things ###

plot_kwargs = dict(
    bins=50,
    smooth=0.9,
    label_kwargs=dict(fontsize=12),
    title_kwargs=dict(fontsize=28),
    quantiles=(0.05,0.95),
    levels=(0.99,0.90,0.50),
    plot_density=False,
    plot_datapoints=False,
    fill_contours=True,
    tick_kwags=dict(fontsize=10),
    max_n_ticks=5,
)
colors = ['tab:blue', 'tab:orange']

### Read data ###

bilby_result_file = glob(f"{args.bilby_dir}/final_result/*result*")[0]
print(f"Loading bilby result from {bilby_result_file}")
bilby_result = bilby.core.result.read_in_result(bilby_result_file)
prior = bilby_result.priors

bilby_data_dump_file = glob(f"{args.bilby_dir}/data/*data_dump*")[0]
print(f"Loading bilby data dump from {bilby_data_dump_file}")
with open(bilby_data_dump_file, 'rb') as ff:
    data_dump = pickle.load(ff)

flow_sample_file = f"{args.flow_dir}/flow_samples.pkl"
print(f"Loading flow samples from {flow_sample_file}")
with open(flow_sample_file, 'rb') as ff:
    flow_dataset = pickle.load(ff)

n_flow_samples = len(flow_dataset)
parameters = list(flow_dataset.keys())
for unwanted_key in [
    'log_draw_prob',
    'log_posterior',
    'log_likelihood',
    'log_prior',
    'log_flow_weight',
    ]:
    if unwanted_key in parameters:
        parameters.remove(unwanted_key)

### Reconstruct likelihood class ###

print("Reconstructing bilby likelihood class")

metadata = bilby_result.meta_data['command_line_args']
sampling_frequency = metadata['sampling_frequency']
duration = metadata['duration']
if metadata['maximum_frequency'] is None:
    metadata['maximum_frequency'] = metadata['sampling_frequency']/2
waveform_arguments = dict(
    reference_frequency=metadata['reference_frequency'],
    waveform_approximant=metadata['waveform_approximant'],
    minimum_frequency=float(metadata['minimum_frequency']),
    maximum_frequency=float(metadata['maximum_frequency']),
    catch_waveform_errors=True,
    pn_spin_order=metadata['pn_spin_order'],
    pn_tidal_order=metadata['pn_tidal_order'],
    pn_phase_order=metadata['pn_phase_order'],
    pn_amplitude_order=metadata['pn_amplitude_order'],
    mode_array=None,
)
interferometers = data_dump.interferometers
waveform_generator = bilby.gw.WaveformGenerator(
    frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
    sampling_frequency=sampling_frequency,
    duration=duration,
    start_time=interferometers.start_time,
    parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
    waveform_arguments=waveform_arguments
)
bilby_likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
    interferometers=interferometers,
    waveform_generator=waveform_generator,
    priors=prior,
    phase_marginalization=metadata['phase_marginalization'],
    distance_marginalization=metadata['distance_marginalization'],
    time_marginalization=metadata['time_marginalization'],
    calibration_marginalization=metadata['calibration_marginalization'],
    distance_marginalization_lookup_table=metadata['distance_marginalization_lookup_table'],
    calibration_lookup_table=metadata['calibration_lookup_table'],
    reference_frame=metadata['reference_frame'],
    time_reference=metadata['time_reference'],
    jitter_time=metadata['jitter_time']
)

### Calculate prior ###

log_prior = 0.
reference_sample = dict()
for param in prior.keys():
    if not isinstance(prior[param], float):
        log_prior += prior[param].ln_prob(flow_dataset[param])
    else:
        reference_sample[param] = prior[param]
print(f'reference sample: {reference_sample}')
log_prior = np.nan_to_num(log_prior, nan=-np.inf)

### define likelihood function for mp ###

def get_log_likelihood(i):
    sample = {param:flow_dataset[param][i] for param in parameters}
    sample.update(reference_sample)
    bilby_likelihood.parameters.update(sample)
    try:
        log_likelihood = bilby_likelihood.log_likelihood()
    except ValueError:
        log_likelihood = -np.inf
    return log_likelihood

### Test likelihood evaluation matches that in result file ###

print(f"Testing likelihood function reproduces likelihoods in result file:")
for i in range(3):
    sample = {param: bilby_result.posterior[param][i] for param in parameters}
    sample.update(reference_sample)
    bilby_likelihood.parameters.update(sample)
    new_ln_l = bilby_likelihood.log_likelihood_ratio()
    old_ln_l = bilby_result.posterior['log_likelihood'].to_numpy()[i]
    print(f"   {i}: new ln_L={new_ln_l}, old_ln_L={old_ln_l} (diff={new_ln_l-old_ln_l})")

### Compute weights ###

chunksize = max(1, n_flow_samples // (cpu_count * 4))

with mp.Pool(processes=cpu_count) as pool:
    log_likelihood = np.array(list(tqdm(
        pool.imap(get_log_likelihood, range(n_flow_samples), chunksize=chunksize),
        total=n_flow_samples
    )))
log_posterior = log_likelihood + log_prior - bilby_result.log_evidence
log_flow_weight = log_posterior - flow_dataset['log_draw_prob']
norm_log_flow_weight = log_flow_weight - logsumexp(log_flow_weight)

flow_dataset['log_posterior'] = log_posterior
flow_dataset['log_likelihood'] = log_likelihood
flow_dataset['log_prior'] = log_prior
flow_dataset['log_flow_weight'] = log_flow_weight
flow_dataset['norm_log_flow_weight'] = norm_log_flow_weight

print(f"Saving weights to {flow_sample_file}")
with open(flow_sample_file, 'wb') as ff:
    pickle.dump(flow_dataset, ff)

### Measure performance ###

norm_flow_weight = np.exp(norm_log_flow_weight)

n_eff = round(np.exp(
    2*logsumexp(log_flow_weight) -
    logsumexp(2*log_flow_weight)
))
efficiency = n_eff/n_flow_samples

print(f"{n_eff} effective samples ({round(efficiency*100,2)}% efficiency)")

if args.plot:
    posterior_plot_data = np.array([bilby_result.posterior[param] for param in parameters]).T
    flow_plot_data = np.array([flow_dataset[param] for param in parameters]).T

    fig = corner(
        posterior_plot_data,
        labels=parameters,
        hist_kwargs=dict(density=True),
        color=colors[0],
        **plot_kwargs
    )
    fig = corner(
        flow_plot_data,
        weights=norm_flow_weight,
        labels=parameters,
        hist_kwargs=dict(density=True),
        color=colors[1],
        **plot_kwargs,
        fig=fig
    )

    data_labels = ["Posterior", "Weighted flow"]
    axes = fig.get_axes()
    axes[-1].legend(
        handles=[
            plt_lines.Line2D([], [], linestyle='-' , color=colors[i], label=data_labels[i])
            for i in range(2)
        ],
        frameon=False, loc='upper right'
    )
    
    reweighted_sample_plot_file = f"{args.flow_dir}/reweighted_flow_samples.png"
    print(f"Saving plot of reweighted samples to {reweighted_sample_plot_file}")
    plt.savefig(reweighted_sample_plot_file, dpi=200, bbox_inches='tight')
    plt.close()

### Rejection sample ###

print("Rejection sampling flow draws")

accept = norm_flow_weight > np.random.uniform(0, max(norm_flow_weight), len(norm_flow_weight))
rejection_sampled_dataset = {param: flow_dataset[param][accept] for param in flow_dataset}
rejection_sampled_dataset = pd.DataFrame(rejection_sampled_dataset)

n_rejection_samples = len(rejection_sampled_dataset)
rejection_sample_efficiency = n_rejection_samples / n_flow_samples
print(f"{n_rejection_samples} unweighted samples ({round(rejection_sample_efficiency*100,2)}% efficiency)")
