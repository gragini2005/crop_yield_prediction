# crop_yield_prediction
This document provides complete documentation for the Crop Yield Prediction Machine Learning model implemented in Python using Google Colab. The model uses Random Forest Regression to predict crop yield based on factors like rainfall, temperature, fertilizer usage, and soil type.

2. Objectives

To develop a machine learning model that predicts crop yield.

To analyze the relationship between environmental and agricultural factors.

To visualize data patterns using statistical charts.

To evaluate the prediction accuracy of the model.

3. Technologies Used

Python

Google Colab

Pandas (Data handling)

NumPy (Numerical operations)

Matplotlib & Seaborn (Visualization)

Scikit-learn (Machine learning model and evaluation)

Model Workflow
Step 1: Install & Import Libraries

All required Python libraries are installed and imported.

Step 2: Load Dataset

A sample dataset is created using a Python dictionary and converted into a Pandas DataFrame.

Step 3: Data Visualization

Pairplot shows relationships among features.

Heatmap displays correlation strengths.

Step 4: Data Preprocessing

Input features (X) include Rainfall, Temperature, Fertilizer, Soil_Type.

Target variable (y) is Yield.

Dataset is split (80% training, 20% testing).

Step 5: Model Training

A Random Forest Regressor is trained using training data.

Step 6: Model Prediction

Predictions are generated on unseen test data.

Step 7: Model Evaluation

Accuracy is assessed using:

Mean Squared Error (MSE)

R² Score

Step 8: Feature Importance

A horizontal bar chart displays how each feature affects prediction.

Step 9: Predict New Input

User can input new values to get predicted yield.

Conclusion

This project provides a clear demonstration of applying machine learning (Random Forest Regression) for agricultural prediction tasks. The model can be expanded using:

Larger real-world datasets

More features (humidity, pH level, sunlight hours)

Hyperparameter tuning for improved accuracy

https://colab.research.google.com/drive/1fOPczpcSXpiLIOrVJGJw86dZCt0gJoRw?usp=sharing
