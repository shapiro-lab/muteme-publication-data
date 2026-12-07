from bol_tools import *
import argparse
from datetime import datetime

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

def main(input_mat, input_idx=[0,1,2,3,4,5,6,7], fitness_idx=[8], obs_var_idx=[9], output_path=None, try_sets=3000):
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

    # parameter scan
    parameter_sets = itertools.product([2, 4, 6, 8], # max_depth
                      [5000], # n_estimators
                      [0.25, 0.5, 0.75, 1.0], # subsample
                      [0.25, 0.5, 0.75, 1.0], # colsample_bytree
                      [0.25, 0.5, 0.75, 1.0], # colsample_bynode
                      [0.25, 0.5, 0.75, 1.0], # colsample_bylevel
                      [1,  5, 10, 20], # min_child_weight
                      [0.03, 0.05, 0.1, 0.2], # learning_rate
                      [0, 0.01, 0.1, 1, 10], # reg_lambda
                      [0, 0.01, 0.1, 1], # gamma
                      [0, 0.01, 0.1, 1, 10],) # reg_alpha
    
    parameter_sets = list(parameter_sets)
    np.random.seed(42)
    sampled_indices = np.random.choice(len(parameter_sets), size=try_sets, replace=False)
    parameter_sets = [parameter_sets[i] for i in sampled_indices]

    parameter_names = ["max_depth", "n_estimators", "subsample", "colsample_bytree", "colsample_bynode", "colsample_bylevel", "min_child_weight", "learning_rate", "reg_lambda",  "gamma", "reg_alpha"]


    withold_high_values_summary_list = []
    cross_validation_summary_list = []
    full_model_summary_list = []
    
    for X_tf_label, y_tf_label, X_tf, y_tf, yvar_tf in transformed_data_list:
        for p_id, parameter_vals in enumerate(parameter_sets):
            test_params=dict(zip(parameter_names, parameter_vals))

            # train the model with the following parameters
            params = {
                "objective": "reg:squarederror",
                "max_depth": test_params["max_depth"],
                "subsample": test_params["subsample"],
                "colsample_bytree": test_params["colsample_bytree"],
                "colsample_bynode": test_params["colsample_bynode"],
                "colsample_bylevel": test_params["colsample_bylevel"],
                "min_child_weight": test_params["min_child_weight"],
                "eta": test_params["learning_rate"],
                "lambda": test_params["reg_lambda"],
                "alpha": test_params["reg_alpha"],
                "gamma": test_params["gamma"],
                "eval_metric": "rmse",
                "seed": 42,
                "nthread": 8,
            }

            # withold high_values, train on low, validate on high, and collect metrics
            if y_tf_label == "log2":
                cutoff = np.log2(1.0 + 1e-3)  # apply the same log2 transformation to the cutoff value
            else:
                cutoff = 1.0

            high_mask = y_tf[:, 0] > cutoff
            X_high = X_tf[high_mask, :]
            y_high = y_tf[high_mask, :]
            X_low = X_tf[~high_mask, :]
            y_low = y_tf[~high_mask, :]

            dtrain = xgb.DMatrix(X_low, label=y_low)
            dval = xgb.DMatrix(X_high, label=y_high)

            booster = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=test_params["n_estimators"],
                evals=[(dval, "val")],
                early_stopping_rounds=25,
                verbose_eval=False,
            )

            best_iteration = booster.best_iteration
            if best_iteration is None:
                best_iteration = test_params["n_estimators"] - 1
            best_score = booster.best_score

            y_pred_train = booster.predict(dtrain, iteration_range=(0, best_iteration + 1))
            y_pred_val = booster.predict(dval, iteration_range=(0, best_iteration + 1))
            train_rho, _ = spearmanr(y_low, y_pred_train)
            val_rho, _ = spearmanr(y_high, y_pred_val)

            if np.isnan(train_rho):
                train_rho = 0.0
            if np.isnan(val_rho):
                val_rho = 0.0

            train_rmse = root_mean_squared_error(y_low, y_pred_train)
            val_rmse = root_mean_squared_error(y_high, y_pred_val)
            stats_dict = test_params.copy()
            stats_dict.update({
                "p_id" : p_id,
                "train_spearman": train_rho,
                "train_rmse": train_rmse,
                "val_spearman": val_rho,
                "val_rmse": val_rmse,
                "train_test_set": "withhold_high_values",
                "best_iteration": best_iteration,
                "best_score": best_score,
                "input_user_transformation": X_tf_label,
                "output_user_transformation": y_tf_label,
            })
        
            withold_high_values_summary_list.append(stats_dict)


            # now do K-fold cross-validation with the same parameters and transformations, but without withholding high values, and collect the mean and standard deviation of the metrics across folds
            kf = KFold(n_splits=5, shuffle=True, random_state=42)

            train_spearman_list = []
            train_rmse_list = []
            val_spearman_list = []
            val_rmse_list = []
            best_iterations_list = []

            for train_index, val_index in kf.split(X_tf):
                X_train, X_val = X_tf[train_index, :], X_tf[val_index, :]
                y_train, y_val = y_tf[train_index, :], y_tf[val_index, :]

                dtrain = xgb.DMatrix(X_train, label=y_train)
                dval = xgb.DMatrix(X_val, label=y_val)

               # params come from above
                booster = xgb.train(
                    params=params,
                    dtrain=dtrain,
                    num_boost_round=test_params["n_estimators"],
                    evals=[(dval, "val")],
                    early_stopping_rounds=25,
                    verbose_eval=False,
                        )
                best_iteration = booster.best_iteration
                best_iterations_list.append(best_iteration)
                if best_iteration is None:
                    best_iteration = test_params["n_estimators"] - 1
                best_score = booster.best_score

                y_pred_train = booster.predict(dtrain, iteration_range=(0, best_iteration + 1))
                y_pred_val = booster.predict(dval, iteration_range=(0, best_iteration + 1))
                train_rho, _ = spearmanr(y_train, y_pred_train)
                val_rho, _ = spearmanr(y_val, y_pred_val)

                if np.isnan(train_rho):
                    train_rho = 0.0
                if np.isnan(val_rho):
                    val_rho = 0.0

                train_rmse = root_mean_squared_error(y_train, y_pred_train)
                val_rmse = root_mean_squared_error(y_val, y_pred_val)

                train_spearman_list.append(train_rho)
                train_rmse_list.append(train_rmse)
                val_spearman_list.append(val_rho)
                val_rmse_list.append(val_rmse)
            
            stats_dict = test_params.copy()
            stats_dict.update({
                "p_id" : p_id,
                "train_spearman_mean": np.mean(train_spearman_list),
                "train_spearman_std": np.std(train_spearman_list),
                "train_rmse_mean": np.mean(train_rmse_list),
                "train_rmse_std": np.std(train_rmse_list),
                "val_spearman_mean": np.mean(val_spearman_list),
                "val_spearman_std": np.std(val_spearman_list),
                "val_rmse_mean": np.mean(val_rmse_list),
                "val_rmse_std": np.std(val_rmse_list),
                "train_test_set": "cross_validation",
                "best_score": best_score,
                "input_user_transformation": X_tf_label,
                "output_user_transformation": y_tf_label,
                "best_median_iteration": np.median(best_iterations_list),
                "best_mean_iteration": np.round(np.mean(best_iterations_list)),
            })

            cross_validation_summary_list.append(stats_dict)


     # save the summary of results to a csv file
    withhold_high_values_summary_df = pd.DataFrame(withold_high_values_summary_list)
    cross_validation_summary_df = pd.DataFrame(cross_validation_summary_list)

    # add the date and time to the final output file name 
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    withhold_high_values_summary_df.to_csv(f"{output_path}/withhold_high_values_summary_{timestamp}.csv", index=False)
    cross_validation_summary_df.to_csv(f"{output_path}/cross_validation_summary_{timestamp}.csv", index=False)

if __name__ == "__main__":
    # argument parsing, want input dataframe and output path for acquisition values
    

    parser = argparse.ArgumentParser(description="Evaluating model architectures for GP model.")
    parser.add_argument("--input_mat", type=str, required=True, help="Path to input matrix file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save acquisition values directory.")
    parser.add_argument("--input_idx", type=int, nargs="+", default=[0,1,2,3,4,5,6,7], help="Indices of input features in the matrix.")
    parser.add_argument("--fitness_idx", type=int, nargs="+", default=[8], help="Indices of fitness values in the matrix.")
    parser.add_argument("--obs_var_idx", type=int, nargs="+", default=[9], help="Indices of observation variance values in the matrix.")
    parser.add_argument("--try_sets", type=int, default=3000, help="Number of parameter sets to try.")
    args = parser.parse_args()

    main(args.input_mat, args.input_idx, args.fitness_idx, args.obs_var_idx, args.output_path, args.try_sets,)