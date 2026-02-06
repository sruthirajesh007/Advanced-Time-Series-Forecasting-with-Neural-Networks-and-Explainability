Multivariate Time Series Forecasting with LSTM
A multivariate time series forecasting project using LSTM (PyTorch) with classical baseline comparisons (ARIMA and Exponential Smoothing) and explainable AI using Integrated Gradients.

Features
•	Synthetic multivariate time-series data generation
•	Multi-step forecasting using LSTM
•	Baseline comparison with ARIMA and Exponential Smoothing
•	Evaluation using MAE, RMSE, and MAPE
•	Explainability using Integrated Gradients
•	Feature importance visualization

Dataset
The dataset consists of 1000 synthetic timesteps with the following features: temperature, humidity, wind, pressure, and energy consumption. The target variable is energy.

Models Implemented
•	LSTM: Multivariate input, sequence length 30, forecast horizon 5, two layers, 64 hidden units
•	ARIMA: Univariate baseline with order (2,1,2)
•	Exponential Smoothing: Additive trend and seasonality with period 30

Evaluation Metrics
•	MAE – Mean Absolute Error
•	RMSE – Root Mean Squared Error
•	MAPE – Mean Absolute Percentage Error

Explainability
Integrated Gradients is used to explain the LSTM predictions by measuring the contribution of each input feature toward the output. The result is visualized as a feature importance bar chart.

Usage
Install the required dependencies and run the main Python script to train the model, evaluate performance, and generate explainability plots.

Author
Sruthi Rajesh


