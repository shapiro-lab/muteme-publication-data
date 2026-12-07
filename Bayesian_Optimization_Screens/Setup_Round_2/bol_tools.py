import numpy as np
import pandas as pd
from scipy.stats import dirichlet
import os
from scipy.stats import median_abs_deviation
from scipy.stats import spearmanr

from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score

import torch
import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import LogExpectedImprovement
from botorch.optim import optimize_acqf
import joblib

import plotly.graph_objects as go
import numpy as np


import matplotlib.pyplot as plt
import seaborn as sns
import bokeh
from bokeh.plotting import figure, show, output_notebook
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.layouts import row, column
output_notebook()

from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.layouts import column
from bokeh.palettes import Category10
import plotly.graph_objects as go

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import numpy as np
import pandas as pd
from scipy.stats import dirichlet
import os

from scipy.stats import median_abs_deviation
from scipy.stats import spearmanr
import torch
from botorch.models import SingleTaskGP
import itertools
from sklearn.model_selection import train_test_split



from botorch.models.transforms import Standardize
from botorch.models.transforms import Normalize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.acquisition.analytic import PosteriorStandardDeviation
from botorch.acquisition.thompson_sampling import PathwiseThompsonSampling
from botorch.acquisition.analytic  import PosteriorMean 

from gpytorch.kernels import ScaleKernel, MaternKernel, RBFKernel

import joblib


import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import bokeh
from bokeh.plotting import figure, show, output_notebook
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.layouts import row, column
output_notebook()

from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.layouts import column
from bokeh.palettes import Category10


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import sys
sys.path.append(os.getcwd())

from bol_tools import *
from sklearn.metrics import r2_score

from botorch.sampling import SobolQMCNormalSampler

from sklearn.model_selection import KFold

from xgboost import XGBRFRegressor, XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.model_selection import GridSearchCV, KFold

from scipy.stats import spearmanr
from sklearn.metrics import make_scorer



##### data transformation functions

def log2_transformation(x, offset=1E-3):
    """Will be applied on a columns of a numpy array"""
    return np.log2(x + offset)  # adding a small constant to all values to avoid log(0)


def log2_transform_y_and_var(y, yvar, offset=1e-6):
    """
    y:     array-like of shape (N,) or (N,1)  - mean observations
    yvar:  array-like of shape (N,) or (N,1)  - variance of observations
    offset: epsilon added inside log to avoid log(0)
    """
    y = np.asarray(y)
    yvar = np.asarray(yvar)

    y_t = np.log2(y + offset)

    # delta method: Var(log2(y+e)) ≈ (1/((y+e) ln2))^2 * Var(y)
    scale = ((y + offset) * np.log(2))
    yvar_t = yvar / (scale ** 2)

    return y_t, yvar_t


### scoring functions

def standardized_residuals(y_true, y_pred, y_var_posterior, y_var_observation):
    """
    Compute standardized residuals for each test point.
    
    Parameters:
    y_true: array-like of shape (N,) - true values
    y_pred: array-like of shape (N,) - predicted mean values from the model
    y_var_posterior: array-like of shape (N,) - posterior variance from the model for each test point
    y_var_observation: array-like of shape (N,) - observation variance (sem^2) for each test point
    
    Returns:
    standardized_residuals: array-like of shape (N,) - standardized residuals for each test point
    """
    # total variance is the sum of the posterior variance and the observation variance
    total_variance = y_var_posterior + y_var_observation
    total_variance = np.clip(total_variance, 1e-12, None)  # avoid division by zero by adding a small constant
    
    # compute standardized residuals
    standardized_residuals = (y_true - y_pred) / np.sqrt(total_variance)
    
    return standardized_residuals

def mean_squared_standardized_residual(y_true, y_pred, y_var_posterior, y_var_observation):
    """ Compute the mean squared standardized residuals across all test points.
    Parameters
    ----------
    y_true: array-like of shape (N,) - true values
    y_pred: array-like of shape (N,) - predicted mean values from the model
    y_var_posterior: array-like of shape (N,) - posterior variance from the
        model for each test point
    y_var_observation: array-like of shape (N,) - observation variance (sem^2) for each test point  
    Returns
    -------
    mean_squared_standardized_residual: float - mean squared standardized residual across all test points
    """
    z = standardized_residuals(y_true, y_pred, y_var_posterior, y_var_observation)
    return np.mean(z**2)

def negative_log_likelihood(y_true, y_pred, y_var_posterior, y_var_observation):
    """ Compute the negative log likelihood of the observed data under the model's predictions, accounting for both posterior and observation uncertainty.
    Parameters
    ----------
    y_true: array-like of shape (N,) - true values
    y_pred: array-like of shape (N,) - predicted mean values from the model
    y_var_posterior: array-like of shape (N,) - posterior variance from the model for each test point
    y_var_observation: array-like of shape (N,) - observation variance (sem^2) for each test point

    Returns
    -------
    nll: float - negative log likelihood of the observed data under the model's predictions
    """
    # total variance is the sum of the posterior variance and the observation variance
    total_variance = y_var_posterior + y_var_observation
    total_variance = np.clip(total_variance, 1e-12, None)  # avoid log(0) and division by zero by adding a small constant
    # compute the negative log likelihood
    nll = 0.5 * np.sum(np.log(2 * np.pi * total_variance) + (y_true - y_pred)**2 / total_variance) / len(y_true)

    return nll

def rmse(y_true, y_pred):
    """ Compute the root mean squared error between true and predicted values.
    Parameters
    ----------
    y_true: array-like of shape (N,) - true values
    y_pred: array-like of shape (N,) - predicted mean values from the model

    Returns
    -------
    rmse: float - root mean squared error between true and predicted values
    """
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    return rmse

##### training models and evaluating them
def fit_gp_MLL(train_X, train_Y, train_Yvar, input_tf=None, outcome_tf=None, covar_module=None): 
    """Fit the GP model with ExactMarginalLogLikelihood as the objective.
    Parameters
    ----------
    train_X : torch.Tensor
        Training inputs
    train_Y : torch.Tensor
        Training targets
    train_Yvar : torch.Tensor
        Training target variances
    input_tf : botorch.models.transforms.InputTransform, optional
        Input transform, by default None
    outcome_tf : botorch.models.transforms.OutcomeTransform, optional
        Outcome transform, by default None
    Returns
    -------
    gp : botorch.models.model.Model
        Fitted GP model
    """
    # Now we fit a Gaussian Process model to this data using BoTorch.
    # we use a SingleTaskGP model with normalization transform. The normalization transform will scale the inputs to [0,1] range.

    gp = SingleTaskGP(
        train_X=train_X,
        train_Y=train_Y,
        train_Yvar=train_Yvar,
        covar_module=covar_module,
        input_transform=input_tf,
        outcome_transform=outcome_tf,
        
    )

    # We then fit the model using ExactMarginalLogLikelihood.
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)
    return gp



def withold_high_values(X, y, yvar, cutoff=1.0, input_tf=None, outcome_tf=None, covar_module=None):
    """ Withhold the values in the dataset that are above the specified cutoff. We will use these as a held-out test set.
    Train on the rest of the data. No cross-validation here.
    Parameters
    ----------
    X : np.ndarray
        Input features
    y : np.ndarray
        Target values
    yvar : np.ndarray
        Target variances
    cutoff : float, optional
        Cutoff value for withholding high values, by default 1.0
    input_tf : botorch.models.transforms.InputTransform, optional
        Input transform, by default None
    outcome_tf : botorch.models.transforms.OutcomeTransform, optional
        Outcome transform, by default None
    covar_module : gpytorch.kernels.Kernel, optional
        Covariance module for the GP, by default None

    Returns
    -------
    results : list
        List of tuples with (train_indices, test_indices, gp_model)
    """
    high_value_indices = np.where(y[:, 0] > cutoff)[0]
    print(len(high_value_indices))
    
    X_val = X[high_value_indices, :]
    y_val = y[high_value_indices]
    yvar_val = yvar[high_value_indices]

    X_train = np.delete(X.copy(), high_value_indices, axis=0)
    y_train = np.delete(y.copy(), high_value_indices, axis=0)
    yvar_train = np.delete(yvar.copy(), high_value_indices, axis=0)


    # evaluate on the held-out test set
    train_X = torch.tensor(X_train, dtype=torch.double)
    train_Y = torch.tensor(y_train[:,0], dtype=torch.double).unsqueeze(-1)
    train_Yvar = torch.tensor(yvar_train[:,0], dtype=torch.double).unsqueeze(-1)
    gp_model = fit_gp_MLL(train_X, train_Y, train_Yvar, input_tf=input_tf, outcome_tf=outcome_tf, covar_module=covar_module)
    

    posterior =  gp_model.posterior(torch.tensor(X_val, dtype=torch.double))
    y_pred = posterior.mean.squeeze(-1).detach().cpu().numpy()
    y_true = y_val[:,0]
    y_posterior_var = posterior.variance.squeeze(-1).detach().cpu().numpy()
    y_true_var = yvar_val[:,0]
 
    return y_true, y_pred, y_posterior_var, y_true_var

### acquisition function evaluation

def eval_acquisition_functions(gp, X_cand_mat, X_cand_df):
    """ Evaluate acquisition functions on candidate points
    Parameters
    ----------
    X_cand_mat : torch.Tensor
        Candidate points to evaluate acquisition functions on, these should already be transformed as needed
    X_cand_df : pd.DataFrame
        DataFrame with candidate points in same order as X_cand_mat
    
    Returns
    -------
    X_cand_df : pd.DataFrame
        DataFrame with acquisition function values
    """

    # acquisition functions with different beta values
    PM = PosteriorMean(model=gp)
    ucb_1 = UpperConfidenceBound(model=gp, beta=1.0)
    ucb_4 = UpperConfidenceBound(model=gp, beta=4.0)
    ucb_9 = UpperConfidenceBound(model=gp, beta=9.0)
    ucb_16 = UpperConfidenceBound(model=gp, beta=16.0)
    ucb_25 = UpperConfidenceBound(model=gp, beta=25.0)
    ucb_36 = UpperConfidenceBound(model=gp, beta=36.0)
    ucb_49 = UpperConfidenceBound(model=gp, beta=49.0)
    ucb_64 = UpperConfidenceBound(model=gp, beta=64.0)
    ucb_81 = UpperConfidenceBound(model=gp, beta=81.0)
    ucb_100 = UpperConfidenceBound(model=gp, beta=100.0)
    ucb_10000 = UpperConfidenceBound(model=gp, beta=10000.0)
    PSTDV = PosteriorStandardDeviation(model=gp)

    # Pathwise Thompson Sampling
    TS = PathwiseThompsonSampling(gp) # evaluate the proposed outcomes on your samples

    
    aq_tuple = [(PM, "PM"),
                (ucb_1, "UCB_1"),
                (ucb_4, "UCB_4"),
                (ucb_9, "UCB_9"),
                (ucb_16, "UCB_16"),
                (ucb_25, "UCB_25"),
                (ucb_36, "UCB_36"),
                (ucb_49, "UCB_49"),
                (ucb_64, "UCB_64"),
                (ucb_81, "UCB_81"),
                (ucb_100, "UCB_100"),
                (ucb_10000, "UCB_10000"),
                (PSTDV, "PSTDV"),
                (TS, "TS")]

    for acqf, name in aq_tuple:
        # evaluate the acquisition function on all valid combos
        acqf_values = acqf(X_cand_mat)
        X_cand_df[name] = acqf_values.detach().cpu().numpy()
    return X_cand_df

def qpo_implementation(gp, X_cand_mat, X_cand_df, M_samples):
    """ Do TS sampling M_samples times. Evaluate each sampled function on the X_cand_mat. If for the"""
    winners = []
    
    for m in range(0, M_samples):
        TS = PathwiseThompsonSampling(gp)
        acqf_values = TS(X_cand_mat)
        # return the index of the highest ranked value
        winner = acqf_values.squeeze(-1).argmax().item()
        winners.append(winner)
    
    # now count the number of times each index won
    from collections import Counter
    winner_counts = Counter(winners)
    # now create a new column in X_cand_df with the frequency of winning
    freq_list = []
    for i in range(X_cand_mat.shape[0]):
        freq = winner_counts.get(i, 0) / M_samples
        freq_list.append(freq)
    X_cand_df["TS_QPO_Freq"] = freq_list
    return X_cand_df


def plot_3d(true_function, gp, train_X, train_Y, candidate_raw, input_tf, aq_fn, input_range=(0,2)):
    grid_size = 50
    x1 = torch.linspace(input_range[0], input_range[1], grid_size)
    x2 = torch.linspace(input_range[0], input_range[1], grid_size)
    X1, X2 = torch.meshgrid(x1, x2, indexing="ij")

    X_grid = torch.stack([X1.reshape(-1), X2.reshape(-1)], dim=-1)

    true_Y = true_function(X_grid)
    true_Y = true_Y.reshape(grid_size, grid_size)

    # Convert tensors to numpy
    X1_np = X1.numpy()
    X2_np = X2.numpy()
    true_Y_np = true_Y.numpy()
    gp.eval()

    with torch.no_grad():
        posterior = gp.posterior(X_grid)
        gp_mean = posterior.mean.squeeze(-1)
        gp_std = posterior.variance.sqrt().squeeze(-1)

    gp_mean = gp_mean.reshape(grid_size, grid_size)
    gp_std  = gp_std.reshape(grid_size, grid_size)

    gp_mean_np = gp_mean.numpy()
    gp_std_np  = gp_std.numpy()

    gp.eval()
    with torch.no_grad():
        # evaluate the acquisition function in the normalized space
        acq_vals = aq_fn(X_grid.unsqueeze(1))  # shape (N, 1)

    acq_surface = acq_vals.squeeze(-1).reshape(grid_size, grid_size)
    acq_surface_np = acq_surface.numpy()


    # we need the plotting area to be bigger to see details
    fig = go.Figure()

    # --- True function surface ---
    fig.add_trace(go.Surface(
        x=X1_np,
        y=X2_np,
        z=true_Y_np,
        surfacecolor=np.zeros_like(true_Y_np),  # constant color field
        colorscale=[[0, "red"], [1, "lightgray"]],
        opacity=0.4,
        name="True function",
        showscale=False,
    ))

    fig.add_trace(go.Surface(
        x=X1_np,
        y=X2_np,
        z=gp_mean_np,              # geometry = GP mean
        surfacecolor=gp_std_np,    # color = GP uncertainty
        colorscale="greys",      # good for uncertainty
        opacity=0.9,
        name="GP mean (colored by uncertainty)",
        colorbar=dict(title="GP σ"),
        showscale=False
    ))

    fig.add_trace(go.Surface(
        x=X1.numpy(),
        y=X2.numpy(),
        z=acq_surface_np,
        colorscale="Viridis",
        opacity=0.9,
       
        name="UCB acquisition",
        colorbar=dict(
        title="Acquisition",
        x=1.15,      # push colorbar right
        y=0.5,
        len=0.75,
    ),
))

    # --- Observed points ---
    fig.add_trace(go.Scatter3d(
        x=train_X[:, 0].numpy(),
        y=train_X[:, 1].numpy(),
        z=train_Y.squeeze(-1).numpy(),
        mode="markers",
        marker=dict(
            color="black",
            size=6,
            symbol="circle"
        ),
        name="Observed points",
    ))



    # ---- candidate point ----
    fig.add_trace(go.Scatter3d(
        x=candidate_raw[:, 0].numpy(),
        y=candidate_raw[:, 1].numpy(),
        z=np.ones(candidate_raw.shape[0]) * true_Y_np.min(), # place it on the base for visibility
        mode="markers",
        marker=dict(color = "blue", size=8, symbol="diamond", opacity=0.2 ),
        name="Candidate Point",
    ))

    # ---- candidate point with evaluation ----
    fig.add_trace(go.Scatter3d(
        x=candidate_raw[:, 0].numpy(),
        y=candidate_raw[:, 1].numpy(),
        z=true_function(candidate_raw).squeeze(-1).numpy(),
        mode="markers",
        marker=dict(color = "blue", size=8, symbol="diamond"),
        name="Candidate Point Evaluated",
    ))


    fig.update_layout(
        title="True Function vs GP Posterior Mean",
        scene=dict(
            xaxis_title="x₁",
            yaxis_title="x₂",
            zaxis_title="f(x)",
        ),
        width=900,
        height=750,
    )
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.1,
                y=1.1,
                buttons=[
                    dict(
                        label="Show All",
                        method="update",
                        args=[{"visible": [True, True, True, True, True, True]}],
                    ),
                    dict(
                        label="True Only",
                        method="update",
                        args=[{"visible": [True, False, False, True, True, True]}],
                    ),
                    dict(
                        label="True + GP Only",
                        method="update",
                        args=[{"visible": [True, True, False, True, True, True]}],
                    ),
                    dict(
                        label="Acquisition Only",
                        method="update",
                        args=[{"visible": [False, False, True, True, True, True]}],
                    ),
                    
                ],
            )
        ]
    )

    fig.show()
