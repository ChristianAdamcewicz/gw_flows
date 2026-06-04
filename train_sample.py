import os

import pickle
from glob import glob
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.lines as plt_lines
from corner import corner
import pandas as pd

import optax
import equinox as eqx
import paramax

from flowjax.bijections import (
    Chain,
    Sandwich,
    Affine,
    Sigmoid,
    LeakyTanh,
    RationalQuadraticSpline,
)
from flowjax.distributions import Normal, Transformed
from flowjax.flows import coupling_flow
from flowjax.train.losses import MaximumLikelihoodLoss
from flowjax.train import fit_to_data
from flowjax_functions import WeightedMaximumLikelihoodLoss, SinhArcsinh

import bilby
from bilby_pipe.bilbyargparser import BilbyArgParser
from bilby_pipe.parser import StoreBoolean
from bilby_pipe.utils import convert_string_to_dict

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
    '--n-samples',
    type=int,
    default=1000000,
    help="Number of samples to draw from trained normalizing flow."
)
parser.add(
    '--parameters',
    action='append',
    help="Parameters to train normalizing flow on."
)
parser.add(
    '--train-kwargs',
    type=str,
    default='{}',
    help="Dictionary of arguments to pass to `flowjax.train.fit_to_data` and optax optimizer."
)
parser.add(
    '--nested-train',
    action=StoreBoolean,
    default=False,
    help="Whether to train on nested samples or posterior samples."
)
parser.add(
    '--load-flow',
    action=StoreBoolean,
    default=True,
    help="Whether to load existing trained flow (provided it exists) or start from scratch."
)
parser.add(
    '--plot',
    action=StoreBoolean,
    default=True,
    help="Whether to plot the loss function, latent space and samples."
)
parser.add(
    '--seed',
    type=int,
    help="Random seed."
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

if args.parameters is None:
    args.parameters = [
        'chirp_mass',
        'mass_ratio',
        'a_1',
        'a_2',
        'tilt_1',
        'tilt_2',
        'phi_12',
        'phi_jl',
        'azimuth',
        'zenith',
        'theta_jn',
        'psi',
        'time_jitter',
    ]

args.train_kwargs = convert_string_to_dict(args.train_kwargs)
train_kwargs = dict(
    learning_rate = 1e-4,
    max_epochs = 500,
    max_patience = 10,
    batch_size = 128,
    val_prop = 0.1,
    clip_value = 5.0
)
train_kwargs.update(args.train_kwargs)

if args.seed is None:
    args.seed = np.random.randint(low=0, high=100000)

### Useful things ###

jax.config.update('jax_enable_x64', True)

random_keys = jax.random.split(
    jax.random.key(args.seed),
    4
)

n_dim = len(args.parameters)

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
posterior_dataset = bilby_result.posterior
prior = bilby_result.priors

bilby_data_dump_file = glob(f"{args.bilby_dir}/data/*data_dump*")[0]
print(f"Loading bilby data dump from {bilby_data_dump_file}")
with open(bilby_data_dump_file, 'rb') as ff:
    data_dump = pickle.load(ff)

posterior_dataset = {param: posterior_dataset[param].to_numpy() for param in args.parameters}
posterior_data = jnp.array([posterior_dataset[param] for param in args.parameters]).T

if args.nested_train:
    print("Using nested samples for training")

    nested_sample_file = f"{args.flow_dir}/nested_samples.pkl"
    print(f"Loading nested samples from {nested_sample_file}")
    with open(nested_sample_file, 'rb') as ff:
        nested_dataset = pickle.load(ff)

    nested_weight = jnp.exp(nested_dataset['log_nested_weight'].to_numpy())
    nested_dataset = {param: nested_dataset[param].to_numpy() for param in args.parameters}
    nested_data = jnp.array([nested_dataset[param] for param in args.parameters]).T

    training_data = (nested_data, nested_weight)
    loss_fn = WeightedMaximumLikelihoodLoss(weight_norm=True)

else:
    print("Using posterior samples for training")

    training_data = posterior_data
    loss_fn = MaximumLikelihoodLoss()

### Setup post-processing transformations ###

lower_bounds = jnp.array([prior[param].minimum for param in args.parameters])
upper_bounds = jnp.array([prior[param].maximum for param in args.parameters])

rebound_affine = Affine(loc=lower_bounds, scale=upper_bounds-lower_bounds)
sigmoid = Sigmoid(shape=(n_dim,))
sinharcsinh = SinhArcsinh(delta=jnp.zeros(n_dim), epsilon=jnp.zeros(n_dim))

transform = Chain([
    sinharcsinh,
    paramax.non_trainable(sigmoid),
    paramax.non_trainable(rebound_affine),
])

# Initialize second affine to regularize data

transformed_posterior_data = jax.vmap(transform.inverse)(posterior_data)
regularize_affine = Affine(
    loc=jnp.mean(transformed_posterior_data, axis=0),
    scale=jnp.std(transformed_posterior_data, axis=0)
)
transform = Chain([
    regularize_affine,
    transform,
])

### Setup base distribution ###

base_dist = Normal(loc=jnp.zeros(n_dim), scale=jnp.ones(n_dim))

### Build normalizing flow ###

flow_layer = Sandwich(RationalQuadraticSpline(knots=8, interval=(-1,1)), LeakyTanh(3.))
flow = coupling_flow(
    random_keys[1],
    base_dist=base_dist,
    transformer=flow_layer,
    flow_layers=16,
    nn_width=128,
    nn_depth=8,
    nn_activation=jax.nn.silu
)
flow = Transformed(flow, transform)

### Train flow or read in trained flow ###

flow_file = f"{args.flow_dir}/trained_flow.eqx"
if os.path.exists(flow_file) and args.load_flow:
    print(f"Loading trained flow from {flow_file}")
    with open(flow_file, 'rb') as ff:
        flow = eqx.tree_deserialise_leaves(ff, flow)
else:
    if args.load_flow:
        print(f"Could not load {flow_file}")
        
    print(f"Training flow with kwargs:")
    for key, value in train_kwargs.items():
        print(f"   {key}: {value}")

    learning_rate = train_kwargs.pop('learning_rate')
    clip_value = train_kwargs.pop('clip_value')

    optimizer = optax.apply_if_finite(
        optax.chain(
            optax.zero_nans(),
            optax.clip_by_global_norm(clip_value),
            optax.adamw(learning_rate)
        ),
        max_consecutive_errors=5
    )

    flow, loss = fit_to_data(
        key=random_keys[2],
        dist=flow,
        data=training_data,
        loss_fn=loss_fn,
        optimizer=optimizer,
        **train_kwargs
    )

    print(f"Achieved minimum validation loss of {min(loss['val'])}")

    print(f"Saving trained flow to {flow_file}")
    with open(flow_file, 'wb') as ff:
        eqx.tree_serialise_leaves(ff, flow)

    if args.plot:
        plt.figure()
        plt.plot(range(len(loss['train'])), loss['train'], label='train')
        plt.plot(range(len(loss['val'])), loss['val'], label='val')
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.title(f'min(loss_val) = {min(loss["val"])}')
        plt.grid(linestyle=':')
        plt.legend(frameon=False)

        loss_plot_file = f"{args.flow_dir}/loss.png"
        print(f"Saving loss plot to {loss_plot_file}")
        plt.savefig(loss_plot_file, dpi=200, bbox_inches='tight')
        plt.close()

### Draw samples ###

print(f"Drawing {args.n_samples} samples from trained flow")

samples = flow.sample(random_keys[3], (args.n_samples,))
log_draw_prob = np.array(flow.log_prob(samples))
samples = np.array(samples)

is_real = (log_draw_prob != -np.inf) & (log_draw_prob == log_draw_prob)
flow_dataset = {param:samples[:,i][is_real] for i, param in enumerate(args.parameters)}
flow_dataset['log_draw_prob'] = log_draw_prob[is_real]
flow_dataset = pd.DataFrame(flow_dataset)

n_samples = sum(is_real)
if n_samples < args.n_samples:
    print(f"Discarded {args.n_samples-n_samples} samples with NaN draw probabilities")

flow_sample_file = f"{args.flow_dir}/flow_samples.pkl"
print(f"Saving new samples to {flow_sample_file}")
with open(flow_sample_file, 'wb') as ff:
    pickle.dump(flow_dataset, ff)

if args.plot:
    posterior_plot_data = np.array(posterior_data)
    flow_plot_data = np.array([flow_dataset[param] for param in args.parameters]).T

    fig = corner(
        posterior_plot_data,
        labels=args.parameters,
        hist_kwargs=dict(density=True),
        color=colors[0],
        **plot_kwargs
    )
    fig = corner(
        flow_plot_data,
        labels=args.parameters,
        hist_kwargs=dict(density=True),
        color=colors[1],
        **plot_kwargs,
        fig=fig
    )

    data_labels = ["Posterior", "Normalizing flow"]
    axes = fig.get_axes()
    axes[-1].legend(
        handles=[
            plt_lines.Line2D([], [], linestyle='-' , color=colors[i], label=data_labels[i])
            for i in range(2)
        ],
        frameon=False, loc='upper right'
    )
    
    flow_sample_plot_file = f"{args.flow_dir}/flow_samples.png"
    print(f"Saving plot of new samples to {flow_sample_plot_file}")
    plt.savefig(flow_sample_plot_file, dpi=200, bbox_inches='tight')
    plt.close()