import os

import pickle
from tqdm import tqdm
from glob import glob
import numpy as np
from scipy.special import logsumexp
import pandas as pd

import bilby
from bilby_pipe.bilbyargparser import BilbyArgParser
from bilby_pipe.parser import StoreBoolean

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
    '--add-posteriors',
    action=StoreBoolean,
    default=True,
    help="Whether to calculate the posterior probability for each nested sample."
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
if not os.path.isdir(args.flow_dir):
    os.makedirs(args.flow_dir)

### Read data ###

bilby_result_file = glob(f"{args.bilby_dir}/final_result/*result*")[0]
print(f"Loading bilby result from {bilby_result_file}")
bilby_result = bilby.core.result.read_in_result(bilby_result_file)
parameters = bilby_result.search_parameter_keys

dynesty_files = sorted(glob(f'{args.bilby_dir}/result/*dynesty*'))
print(f"Found {len(dynesty_files)} dynesty files")

datasets = []
log_evidences = []
for dynesty_file in dynesty_files:
    print(f"Loading {dynesty_file}")
    with open(dynesty_file, 'rb') as ff:
        sampler = pickle.load(ff)
    dataset = pd.DataFrame(sampler.samples, columns=parameters)
    dataset["log_nested_weight"] = np.array(sampler.logwt)
    datasets.append(dataset)
    log_evidences.append(sampler.logz[-1])
nested_dataset = pd.concat(datasets).reset_index()

nested_dataset["log_nested_weight"] -= logsumexp(log_evidences)

n_eff = round(np.exp(
    2*logsumexp(nested_dataset['log_nested_weight']) -
    logsumexp(2*nested_dataset['log_nested_weight'])
))
n_nested_samples = len(nested_dataset)

print(f"Found {n_nested_samples} nested samples with n_eff={n_eff}")
print(f"Compared to {len(bilby_result.posterior)} unweighted posterior samples")

### Calculate posterior probs ###
if args.add_posteriors:
    print("Computing posterior probabilities for nested samples")

    import multiprocessing as mp
    if args.cpu_count is None:
        cpu_count = mp.cpu_count()
    else:
        cpu_count = min(args.cpu_count, mp.cpu_count())
    print(f"Using {cpu_count} cores ({mp.cpu_count()} available)")

    # Load data dump #

    bilby_data_dump_file = glob(f"{args.bilby_dir}/data/*data_dump*")[0]
    print(f"Loading bilby data dump from {bilby_data_dump_file}")
    with open(bilby_data_dump_file, 'rb') as ff:
        data_dump = pickle.load(ff)
    prior = bilby_result.priors

    # Reconstruct likelihood class #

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

    # Calculate prior #

    log_prior = 0.
    reference_sample = dict()
    for param in prior.keys():
        if not isinstance(prior[param], float):
            log_prior += prior[param].ln_prob(nested_dataset[param])
        else:
            reference_sample[param] = prior[param]
    print(f'reference sample: {reference_sample}')
    log_prior = np.nan_to_num(log_prior, nan=-np.inf)

    # define likelihood function for mp #

    def get_log_likelihood(i):
        sample = {param:nested_dataset[param][i] for param in parameters}
        sample.update(reference_sample)
        bilby_likelihood.parameters.update(sample)
        try:
            log_likelihood = bilby_likelihood.log_likelihood()
        except ValueError:
            log_likelihood = -np.inf
        return log_likelihood
    
    # Test likelihood evaluation matches that in result file #

    print(f"Testing likelihood function reproduces likelihoods in result file:")
    for i in range(3):
        sample = {param: bilby_result.posterior[param][i] for param in parameters}
        sample.update(reference_sample)
        bilby_likelihood.parameters.update(sample)
        new_ln_l = bilby_likelihood.log_likelihood_ratio()
        old_ln_l = bilby_result.posterior['log_likelihood'].to_numpy()[i]
        print(f"   {i}: new ln_L={new_ln_l}, old_ln_L={old_ln_l} (diff={new_ln_l-old_ln_l})")

    # Compute posterior #

    chunksize = max(1, n_nested_samples // (cpu_count * 4))

    with mp.Pool(processes=cpu_count) as pool:
        log_likelihood = np.array(list(tqdm(
            pool.imap(get_log_likelihood, range(n_nested_samples), chunksize=chunksize),
            total=n_nested_samples
        )))
    log_posterior = log_likelihood + log_prior - bilby_result.log_evidence

    nested_dataset['log_posterior'] = log_posterior
    nested_dataset['log_likelihood'] = log_likelihood
    nested_dataset['log_prior'] = log_prior

### Save output ###

nested_sample_file = f"{args.flow_dir}/nested_samples.pkl"
print(f"Saving nested samples to {nested_sample_file}")
with open(nested_sample_file, 'wb') as ff:
    pickle.dump(nested_dataset, ff)