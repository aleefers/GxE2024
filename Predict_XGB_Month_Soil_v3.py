import os
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb

##############################################################################
# Combined Training + Testing in One Script
# Using drop_duplicates() to ensure one row per (Env, Hybrid).
##############################################################################

# 1) Helper function to drop columns and return X, y
def prepare_xy(df):
    """
    Drops 'Yield_Mg_ha', 'Hybrid', 'Env', 'Field_Location' (if present)
    and returns X (numpy array), y (numpy array).
    If 'Yield_Mg_ha' is not in df, y will be None (e.g., for future predictions).
    """
    y = df["Yield_Mg_ha"].values if "Yield_Mg_ha" in df.columns else None
    X = df.drop(columns=["Yield_Mg_ha", "Hybrid", "Env", "Field_Location"], errors="ignore")
    return X.values, y

##############################################################################
# 2) Training Code
##############################################################################
def train_model():
    print("==== Training Phase ====")
    
    # A) Load training files
    train_yield = pd.read_csv("w_Train_Trait_Filtered_out4.csv")
    train_geno  = pd.read_csv("HybridMarkerProfile_AddDom_400.csv")
    train_soil  = pd.read_csv("Training_Soil_Data_2024_Scaled.csv")
    train_wth   = pd.read_csv("Train_Merged_Weather_Scaled_Irrigation_Monthly.csv")
    #   If you need annual weather, replace above with your annual file.

    # B) Merge (yield -> genotype -> soil -> weather)
    df_train_merged = (
        train_yield
        .merge(train_geno, on="Hybrid", how="inner")
        .merge(train_soil, on="Env",    how="inner")
        .merge(train_wth,  on="Env",    how="inner")
    )

    # C) Drop duplicates so each (Env, Hybrid) is unique
    df_train_merged.drop_duplicates(subset=["Env", "Hybrid"], keep="first", inplace=True)

    # D) Prepare X, y
    X_train, y_train = prepare_xy(df_train_merged)
    
    # E) Define best parameters (pre-determined)
    best_params = {
        'n_estimators': 350,
        'max_depth': 7,
        'learning_rate': 0.1,
        'subsample': 1.0,
        'colsample_bytree': 1.0
    }

    # F) Train XGBRegressor
    final_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        **best_params
    )
    final_model.fit(X_train, y_train)
    
    # G) Pickle the final model
    with open("XGB_Geno_Weather_Soil_Model.pkl", "wb") as f:
        pickle.dump(final_model, f)

    print("Model trained on 100% data and saved as 'XGB_Geno_Weather_Soil_Model.pkl'.")


##############################################################################
# 3) Testing Code
##############################################################################
def test_model():
    print("\n==== Testing Phase ====")

    # A) Load the final model
    with open("XGB_Geno_Weather_Soil_Model.pkl", "rb") as f:
        final_model = pickle.load(f)
    print("Loaded 'XGB_Geno_Weather_Soil_Model.pkl' for inference.")

    # B) Load testing files
    test_submission = pd.read_csv("Test_Submission_Loc_2024.csv")
    test_soil       = pd.read_csv("Testing_Soil_Data_2024_Scaled.csv")
    test_geno       = pd.read_csv("HybridMarkerProfile_AddDom_400.csv")
    test_wth        = pd.read_csv("Test_Merged_Weather_Scaled_Irrigation_Monthly.csv")
    #   If you used annual weather in training, load the annual file here instead.

    # C) Subset the test submission to keep only Env present in test_soil
    valid_soil_envs = set(test_soil["Env"].unique())
    test_submission_subset = test_submission[test_submission["Env"].isin(valid_soil_envs)].copy()

    # D) Merge (submission subset -> genotype -> soil -> weather)
    df_test_merged = (
        test_submission_subset
        .merge(test_geno, on="Hybrid", how="inner")
        .merge(test_soil, on="Env",    how="inner")
        .merge(test_wth,  on="Env",    how="inner")
    )

    # E) Drop duplicates so each (Env, Hybrid) is unique
    df_test_merged.drop_duplicates(subset=["Env","Hybrid"], keep="first", inplace=True)

    # F) Prepare X_test & Predict
    X_test, _ = prepare_xy(df_test_merged)
    test_preds = final_model.predict(X_test)

    # G) Save or view predictions
    #   We'll attach them as 'Yield_Mg_ha' or 'Predicted_Yield_Mg_ha'
    df_test_merged["Predicted_Yield_Mg_ha"] = test_preds

    # Keep only columns of interest
    df_results = df_test_merged[["Env", "Hybrid", "Predicted_Yield_Mg_ha"]].copy()
    df_results.to_csv("Submission_XGB_MonthSoil_2024.csv", index=False)

    print("Predictions saved to 'Submission_XGB_MonthSoil_2024.csv' with [Env, Hybrid, Predicted_Yield_Mg_ha].")


##############################################################################
# 4) Main Execution
##############################################################################
if __name__ == "__main__":
    # 1) Train the model on full training set
    train_model()
    
    # 2) Make predictions on test data
    test_model()
