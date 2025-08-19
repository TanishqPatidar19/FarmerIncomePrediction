#!/usr/bin/env python
# coding: utf-8

# In[33]:


import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error
from xgboost import XGBRegressor


# In[34]:


# 1. Load train and test
train_df = pd.read_csv("LTFtrain.csv")
test_df  = pd.read_csv("LTFtest.csv")


# In[35]:


# Save original test data (to merge back later)
test_original = test_df.copy()


# In[36]:


# 2. Drop irrelevant columns for modeling
drop_cols = ["FarmerID","Zipcode","Location","Address type"]
train_df = train_df.drop(drop_cols, axis="columns", errors="ignore")
test_df  = test_df.drop(drop_cols, axis="columns", errors="ignore")


# In[37]:


# 3. Drop constant / high-missing cols
train_df = train_df.loc[:, train_df.nunique() > 1]
train_df = train_df.loc[:, train_df.isnull().mean() < 0.4]
test_df  = test_df[[c for c in train_df.columns if c != "Target_Variable/Total Income"]]


# In[38]:


# 4. Fix temperature columns
cols = [
    "K022-Ambient temperature (min & max)",
    "K021-Ambient temperature (min & max)",
    "R021-Ambient temperature (min & max)",
    "R020-Ambient temperature (min & max)"
]
for col in cols:
    if col in train_df.columns:
        train_df[col] = train_df[col].apply(lambda val: 
            (float(val.split('/')[0]) + float(val.split('/')[1]))/2 if isinstance(val, str) and '/' in val else val)
    if col in test_df.columns:
        test_df[col] = test_df[col].apply(lambda val: 
            (float(val.split('/')[0]) + float(val.split('/')[1]))/2 if isinstance(val, str) and '/' in val else val)


# In[39]:


# 5. Encode categorical features (with unseen handling)
categorical_cols = train_df.select_dtypes(include=['object','category']).columns
for col in categorical_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    test_df[col] = test_df[col].map(lambda s: s if s in le.classes_ else "Unknown")
    if "Unknown" not in le.classes_:
        le.classes_ = np.append(le.classes_, "Unknown")
    test_df[col] = le.transform(test_df[col].astype(str))


# In[40]:


# 6. Define features & target
X_full = train_df.drop(['Target_Variable/Total Income','Non_Agriculture_Income'], axis=1, errors="ignore")
y_full = train_df['Target_Variable/Total Income']


# In[41]:


# 7. Cross-validation with XGBoost (log-transform target)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
mape_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_full), 1):
    X_tr, X_val = X_full.iloc[train_idx], X_full.iloc[val_idx]
    y_tr, y_val = y_full.iloc[train_idx], y_full.iloc[val_idx]

    # log-transform target
    y_tr_log = np.log1p(y_tr)

    model_cv = XGBRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model_cv.fit(X_tr, y_tr_log)

    y_val_pred_log = model_cv.predict(X_val)
    y_val_pred = np.expm1(y_val_pred_log)

    mape = mean_absolute_percentage_error(y_val, y_val_pred)
    mape_scores.append(mape)

    print(f"Fold {fold} MAPE: {mape:.4f}")

print("Mean CV MAPE (XGBoost + log transform):", np.mean(mape_scores))


# In[42]:


# 8. Train final XGBoost model on full data
y_full_log = np.log1p(y_full)
final_model = XGBRegressor(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
final_model.fit(X_full, y_full_log)


# In[43]:


# 9. Predict on test dataset
X_test = test_df[X_full.columns]  # align columns
y_pred_log = final_model.predict(X_test)
y_pred = np.expm1(y_pred_log)


# In[44]:


# 10. Insert predictions into Target_Variable/Total Income
test_original['Target_Variable/Total Income'] = y_pred

# Save with all original columns (including FarmerID)
test_original.to_csv("LTFtest_with_predictions.csv", index=False)

print("✅ Predictions saved to LTFtest_with_predictions.csv")


# In[ ]:





# In[ ]:




