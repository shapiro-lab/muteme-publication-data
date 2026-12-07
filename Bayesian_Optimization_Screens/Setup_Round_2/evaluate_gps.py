from bol_tools import *
import argparse
from datetime import datetime


def make_kernel(kernel_label, d):
    if kernel_label == "RBF":
        return None

    nu = {
        "Matern_2.5": 2.5,
        "Matern_1.5": 1.5,
        "Matern_0.5": 0.5,
    }[kernel_label]

    return ScaleKernel(
        MaternKernel(nu=nu, ard_num_dims=d)
    )

def main(input_mat, input_idx=[0,1,2,3,4,5,6], fitness_idx=[7], obs_var_idx=[8], output_path=None):
    # load data matrix that is numpy array. 
    dataset_mat = np.load(input_mat)
    
    # extract input features, fitness values, and observation variances using the provided indices
    X = dataset_mat[:, input_idx]
    y = dataset_mat[:, fitness_idx]
    yvar = dataset_mat[:, obs_var_idx]

    print(f"Loaded dataset with {X.shape[0]} samples and {X.shape[1]} input features.")
    print(f"Fitness values shape: {y.shape}, Observation variances shape: {yvar.shape}")

    # create sets of input features, fitness values, and observation variances for training the GP model while applying different transformations to the input features and fitness values

    transformed_data_list = [("linear", "linear", X, y, yvar),
                             
                             ("log2", "linear", log2_transformation(X, offset=1e-3), y, yvar),

                             ("linear", "log2", X, *log2_transform_y_and_var(y, yvar, offset=1e-3)),

                             ("log2", "log2", log2_transformation(X, offset=1e-3), *log2_transform_y_and_var(y, yvar, offset=1e-3)),
                ]

    withold_high_values_summary_list = []
    cross_validation_summary_list = []
    full_model_summary_list = []

    kernel_list = [
    "RBF",
    "Matern_2.5",
    "Matern_1.5",
    "Matern_0.5",
    ]
    for X_tf_label, y_tf_label, X_tf, y_tf, yvar_tf in transformed_data_list:
            # create a list of kernels to test, including RBF and Matern
        for kernel_label in kernel_list:
            
            print(f"Evaluating model with input transformation: {X_tf_label} and output transformation: {y_tf_label} and kernel: {kernel_label}")
            
            # evaluate the model based on witheld high data training and testing
            if y_tf_label == "log2":
                cutoff = np.log2(1.0 + 1e-3)  # apply the same log2 transformation to the cutoff value
            else:
                cutoff = 1.0

            try:
                y_true, y_pred, y_posterior_var, y_true_var = withold_high_values(X=X_tf, y=y_tf, yvar=yvar_tf, cutoff=cutoff, input_tf=Normalize(d=X_tf.shape[1]), outcome_tf=Standardize(m=1), covar_module=make_kernel(kernel_label, X_tf.shape[1]))
                
                line_item = {
                    "test_method": "withhold_high_values",
                    "input_user_transformation": X_tf_label,
                    "output_user_transformation": y_tf_label,
                    "kernel": kernel_label,
                    "rmse": rmse(y_true, y_pred),
                    "r2": r2_score(y_true, y_pred),
                    "spearman_r": spearmanr(y_true, y_pred)[0],
                    "spearman_p": spearmanr(y_true, y_pred)[1],
                    "MSSR": mean_squared_standardized_residual(y_true, y_pred, y_posterior_var, y_true_var),
                    "nll" : negative_log_likelihood(y_true=y_true, y_pred=y_pred, y_var_posterior=y_posterior_var, y_var_observation=y_true_var)
                }
            except Exception as e:
                print(f"withhold_high_values FAILED: X={X_tf_label}, y={y_tf_label}, kernel={kernel_label}, error={e}")
                line_item ={
                    "test_method": "withhold_high_values",
                    "input_user_transformation": X_tf_label,
                    "output_user_transformation": y_tf_label,
                    "kernel": kernel_label,
                    "rmse": np.nan,
                    "r2": np.nan,
                    "spearman_r": np.nan,
                    "spearman_p": np.nan,
                    "MSSR": np.nan,
                    "nll": np.nan,
                }

            withold_high_values_summary_list.append(line_item)
            
            # evaluate the model based on K-fold cross-validation
            kf = KFold(n_splits=5, shuffle=True, random_state=41)
            
            kf_rmse_list = []
            kf_r2_list = []
            kf_spearman_r_list = []
            kf_spearman_p_list = []
            kf_nll_list = []
            kf_mssr_list = []


            for train_index, test_index in kf.split(X_tf, y_tf):
                train_X = torch.tensor( X_tf[train_index, :], dtype=torch.double)
                train_Y = torch.tensor(y_tf[train_index, 0], dtype=torch.double).unsqueeze(-1)
                train_Yvar = torch.tensor(yvar_tf[train_index, 0], dtype=torch.double).unsqueeze(-1)

                try: 
                    gp_model = fit_gp_MLL(train_X, train_Y, train_Yvar, input_tf=Normalize(d=X_tf.shape[1]), outcome_tf=Standardize(m=1), covar_module=make_kernel(kernel_label, X_tf.shape[1]))

                    posterior = gp_model.posterior(torch.tensor(X_tf[test_index, :], dtype=torch.double))

                    y_pred = posterior.mean.squeeze(-1).detach().cpu().numpy()
                    y_true = y_tf[test_index, 0]
                    y_posterior_var = posterior.variance.squeeze(-1).detach().cpu().numpy()
                    y_true_var = yvar_tf[test_index, 0]

                    # collect metrics for this fold and append to lists
                    kf_rmse_list.append(rmse(y_true, y_pred))
                    kf_r2_list.append(r2_score(y_true, y_pred))
                    kf_spearman_r_list.append(spearmanr(y_true, y_pred)[0])
                    kf_spearman_p_list.append(spearmanr(y_true, y_pred)[1])
                    kf_nll_list.append(negative_log_likelihood(y_true=y_true, y_pred=y_pred, y_var_posterior=y_posterior_var, y_var_observation=y_true_var))
                    kf_mssr_list.append(mean_squared_standardized_residual(y_true, y_pred, y_posterior_var, y_true_var))
                except Exception as e:
                    print(f"CROSS-VALIDATION FOLD FAILED: X={X_tf_label}, y={y_tf_label}, kernel={kernel_label}, error={e}")
                    kf_rmse_list.append(np.nan)
                    kf_r2_list.append(np.nan)
                    kf_spearman_r_list.append(np.nan)
                    kf_spearman_p_list.append(np.nan)
                    kf_nll_list.append(np.nan)
                    kf_mssr_list.append(np.nan)
            
            line_item_cv = {
                "test_method": "cross_validation",
                "input_user_transformation": X_tf_label,
                "output_user_transformation": y_tf_label,
                "kernel": kernel_label,
                "rmse_mean": np.nanmean(kf_rmse_list),
                "rmse_std": np.nanstd(kf_rmse_list),
                "r2_mean": np.nanmean(kf_r2_list),
                "r2_std": np.nanstd(kf_r2_list),
                "spearman_r_mean": np.nanmean(kf_spearman_r_list),
                "spearman_r_std": np.nanstd(kf_spearman_r_list),
                "spearman_p_mean": np.nanmean(kf_spearman_p_list),
                "spearman_p_std": np.nanstd(kf_spearman_p_list),
                "nll_mean": np.nanmean(kf_nll_list),
                "nll_std": np.nanstd(kf_nll_list),
                "MSSR_mean": np.nanmean(kf_mssr_list),
                "MSSR_std": np.nanstd(kf_mssr_list)
                }
            cross_validation_summary_list.append(line_item_cv)
        
            # finally train the model on the full dataset 
            try:
                gp_model_full = fit_gp_MLL(torch.tensor(X_tf, dtype=torch.double),
                                        torch.tensor(y_tf[:,0], dtype=torch.double).unsqueeze(-1),
                                        torch.tensor(yvar_tf[:,0], dtype=torch.double).unsqueeze(-1),
                                        input_tf=Normalize(d=X_tf.shape[1]),
                                        outcome_tf=Standardize(m=1),
                                        covar_module=make_kernel(kernel_label, X_tf.shape[1]))
            
                posterior = gp_model_full.posterior(torch.tensor(X_tf, dtype=torch.double))

                y_pred = posterior.mean.squeeze(-1).detach().cpu().numpy()
                y_true = y_tf[:, 0]
                y_posterior_var = posterior.variance.squeeze(-1).detach().cpu().numpy()
                y_true_var = yvar_tf[:, 0]
                
                line_item_full = {
                    "test_method": "full_dataset",
                    "input_user_transformation": X_tf_label,
                    "output_user_transformation": y_tf_label,
                    "kernel": kernel_label,
                    "rmse": rmse(y_true, y_pred),
                    "r2": r2_score(y_true, y_pred),
                    "spearman_r": spearmanr(y_true, y_pred)[0],
                    "spearman_p": spearmanr(y_true, y_pred)[1],
                    "MSSR": mean_squared_standardized_residual(y_true, y_pred, y_posterior_var, y_true_var),
                    "nll" : negative_log_likelihood(y_true=y_true, y_pred=y_pred, y_var_posterior=y_posterior_var, y_var_observation=y_true_var)
                }

                full_model_summary_list.append(line_item_full)
                # save this full model
                full_model_filename = f"{output_path}/gp_model_full_{X_tf_label}_{y_tf_label}_{kernel_label}.pkl"
                joblib.dump(gp_model_full, full_model_filename)
        
            except Exception as e:
                print(f"FULL MODEL FIT FAILED: X={X_tf_label}, y={y_tf_label}, kernel={kernel_label}, error={e}")
                full_model_summary_list.append({
                    "test_method": "full_dataset",
                    "input_user_transformation": X_tf_label,
                    "output_user_transformation": y_tf_label,
                    "kernel": kernel_label,
                    "rmse": np.nan,
                    "r2": np.nan,
                    "spearman_r": np.nan,
                    "spearman_p": np.nan,
                    "MSSR": np.nan,
                    "nll": np.nan,
                })


    # save the summary of results to a csv file
    withhold_high_values_summary_df = pd.DataFrame(withold_high_values_summary_list)
    cross_validation_summary_df = pd.DataFrame(cross_validation_summary_list)
    full_model_summary_df = pd.DataFrame(full_model_summary_list)
    # add the date and time to the final output file name 
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    withhold_high_values_summary_df.to_csv(f"{output_path}/withhold_high_values_summary_{timestamp}.csv", index=False)
    cross_validation_summary_df.to_csv(f"{output_path}/cross_validation_summary_{timestamp}.csv", index=False)
    full_model_summary_df.to_csv(f"{output_path}/full_model_summary_{timestamp}.csv", index=False)


if __name__ == "__main__":
    # argument parsing, want input dataframe and output path for acquisition values
    

    parser = argparse.ArgumentParser(description="Evaluating model architectures for GP model.")
    parser.add_argument("--input_mat", type=str, required=True, help="Path to input matrix file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save acquisition values directory.")
    parser.add_argument("--input_idx", type=int, nargs="+", default=[0,1,2,3,4,5,6], help="Indices of input features in the matrix.")
    parser.add_argument("--fitness_idx", type=int, nargs="+", default=[7], help="Indices of fitness values in the matrix.")
    parser.add_argument("--obs_var_idx", type=int, nargs="+", default=[8], help="Indices of observation variance values in the matrix.")
    args = parser.parse_args()

    main(args.input_mat, args.input_idx, args.fitness_idx, args.obs_var_idx, args.output_path)