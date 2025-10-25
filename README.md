# Housing Price Prediction with Linear Regression

## 📋 Overview

This project implements a **Housing Price Prediction** system using **Linear Regression**, one of the fundamental machine learning algorithms. The program demonstrates how to:

- Load and analyze data from CSV files
- Visualize relationships in data
- Train a predictive model
- Make predictions on new data
- Handle user input with proper validation

## 🎯 Objectives

1. **Data Handling**: Using `pandas` to load and manipulate CSV data
2. **Data Visualization**: Creating plots with `matplotlib` to understand data patterns
3. **Machine Learning**: Training a linear regression model with `scikit-learn`
4. **Model Evaluation**: Understanding metrics like R² score and RMSE

## 📁 Files in This Project

```
/
├── housing_data.csv              # Sample dataset (25 houses)
├── housing_price_predictor.py    # Main program
└── README.md                     # This file
```

## 🔧 Installation & Setup

### Prerequisites

You need Python 3.7 or higher installed on your system.

### Install Required Libraries

Open your terminal and run:

```bash
pip install pandas matplotlib scikit-learn numpy
```

Or if you're using Python 3 specifically:

```bash
pip3 install pandas matplotlib scikit-learn numpy
```

## 🚀 How to Run the Program

1. **Navigate to the project directory:**

   ```bash
   cd /ml-price-prediction-with-linear-regression
   ```

2. **Run the program:**

   ```bash
   python housing_price_predictor.py
   ```

   Or:

   ```bash
   python3 housing_price_predictor.py
   ```

3. **Follow the interactive prompts:**
   - View data statistics
   - See visualizations of the data (close to continue)
   - View the trained model parameters (close to continue)
   - Enter house sizes to get price predictions

## 📊 Understanding the Data

The `housing_data.csv` file contains:

- **Size (sqft)**: House size in square feet (850 - 2900 sqft)
- **Price ($)**: House price in dollars ($175,000 - $565,000)

The data shows a positive correlation: larger houses generally cost more.

## 🧠 How Linear Regression Works

### The Concept

Linear regression finds the "best fit" line through your data points. The line equation is:

```
Price = (Coefficient × Size) + Intercept
```

Where:

- **Coefficient (slope)**: How much the price changes per square foot
- **Intercept**: The baseline price (theoretically, price when size = 0)

### Training Process

1. **Input**: Historical data (house sizes and their actual prices)
2. **Learning**: Algorithm finds the line that minimizes prediction errors
3. **Output**: A model that can predict prices for new house sizes

### Model Evaluation

- **R² Score** (0 to 1): How well the model fits the data

  - 1.0 = Perfect fit
  - 0.7+ = Good fit
  - Below 0.5 = Poor fit

- **RMSE** (Root Mean Square Error): Average prediction error in dollars
  - Lower is better
  - Tells you how far off predictions might be

## 🔍 Program Structure

### Main Functions

1. **`load_data(filename)`**

   - Loads CSV file using pandas
   - Handles file not found errors
   - Returns DataFrame

2. **`explore_data(data)`**

   - Displays statistical summary
   - Shows mean, min, max, median for size and price
   - Helps understand the dataset

3. **`visualize_data(data)`**

   - Creates scatter plot of size vs. price
   - Shows the relationship visually

4. **`train_model(data)`**

   - Trains linear regression model
   - Calculates and displays model parameters
   - Evaluates model performance
   - Returns trained model

5. **`visualize_model(data, model)`**

   - Shows data points with regression line
   - Displays model equation on plot
   - Helps visualize model fit

6. **`get_user_input()`**

   - Prompts user for house size
   - Validates input (positive number, reasonable size)
   - Handles errors gracefully

7. **`predict_price(model, size)`**
   - Uses trained model to predict price
   - Takes house size as input
   - Returns predicted price

## 💡 Example Usage

```
Enter house size in square feet: 1800

------------------------------------------------------------
PREDICTION RESULT
------------------------------------------------------------
House Size:       1,800 sqft
Predicted Price:  $345,234.56
------------------------------------------------------------
```

## 🛠️ Error Handling

The program handles various error scenarios:

- ✅ **File not found**: Graceful error message if CSV is missing
- ✅ **Invalid input**: Catches non-numeric entries
- ✅ **Negative values**: Rejects negative house sizes
- ✅ **Unrealistic values**: Warns about unusually large sizes
- ✅ **Out of range**: Warns when predicting outside training data range

## 📚 Libraries Used

- **pandas**: Data manipulation and CSV handling
- **matplotlib**: Data visualization
- **scikit-learn**: Machine learning (LinearRegression)
- **numpy**: Numerical operations

---

**Happy Learning! 🚀**
