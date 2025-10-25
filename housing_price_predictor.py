"""
Housing Price Prediction using Linear Regression
=================================================
This program predicts housing prices based on house sizes using linear regression.
It demonstrates data loading, visualization, model training, and prediction.

Required libraries: pandas, matplotlib, scikit-learn, numpy
Install with: pip install pandas matplotlib scikit-learn numpy
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import sys


# Load housing data from a CSV file.
def load_data(filename='housing_data.csv'):
    try:
        data = pd.read_csv(filename)
        print(f"✅ Successfully loaded data from {filename}")
        print(f"  Dataset contains {len(data)} rows\n")
        return data
    except FileNotFoundError:
        print(f"❌ Error: File '{filename}' not found.")
        print("  Please ensure the CSV file is in the same directory as this program.")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        sys.exit(1)

# Display basic statistics and information about the dataset.
def explore_data(data):
    print("=" * 60)
    print("DATA EXPLORATION")
    print("=" * 60)
    
    # Display column names
    print("\nColumns in dataset:")
    print(data.columns.tolist())
    
    # Display first few rows
    print("\nFirst 5 rows of data:")
    print(data.head())
    
    # Display statistical summary
    print("\nStatistical Summary:")
    print(data.describe())
    
    # Display specific statistics
    print("\n" + "-" * 60)
    print("Key Statistics:")
    print("-" * 60)
    size_col = data.columns[0]  # Assuming first column is Size
    price_col = data.columns[1]  # Assuming second column is Price
    
    print(f"{size_col}:")
    print(f"  Mean:   {data[size_col].mean():.2f}")
    print(f"  Min:    {data[size_col].min():.2f}")
    print(f"  Max:    {data[size_col].max():.2f}")
    print(f"  Median: {data[size_col].median():.2f}")
    
    print(f"\n{price_col}:")
    print(f"  Mean:   ${data[price_col].mean():,.2f}")
    print(f"  Min:    ${data[price_col].min():,.2f}")
    print(f"  Max:    ${data[price_col].max():,.2f}")
    print(f"  Median: ${data[price_col].median():,.2f}")
    print()

# Create a scatter plot to visualize the relationship between house size and price.
def visualize_data(data):
    size_col = data.columns[0]
    price_col = data.columns[1]
    
    plt.figure(figsize=(10, 6))
    plt.scatter(data[size_col], data[price_col], color='blue', alpha=0.6, s=50)
    plt.xlabel(size_col, fontsize=12)
    plt.ylabel(price_col, fontsize=12)
    plt.title('Housing Prices vs. Size', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("✅ Opening data visualization (close window to continue)...\n")
    plt.show()

# Train a linear regression model on the housing data.
# return: tuple (model, X, y) - The trained model, features, and target values
def train_model(data):
    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)
    
    # Prepare the data
    # X (features): house size - needs to be 2D array for sklearn
    # y (target): house price - can be 1D array
    size_col = data.columns[0]
    price_col = data.columns[1]
    
    X = data[[size_col]].values  # Double brackets to keep it as 2D DataFrame
    y = data[price_col].values
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X, y)
    
    # Make predictions on training data to calculate metrics
    y_pred = model.predict(X)
    
    # Display model parameters
    print("\n✅ Model trained successfully!")
    print("\nModel Parameters:")
    print("-" * 60)
    print(f"Coefficient (slope):     {model.coef_[0]:.2f}")
    print(f"  → For every 1 sqft increase, price increases by ${model.coef_[0]:.2f}")
    print(f"\nIntercept (y-intercept): ${model.intercept_:,.2f}")
    print(f"  → Base price when size is 0 sqft")
    
    # Display model performance metrics
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    print(f"\nModel Performance:")
    print("-" * 60)
    print(f"R² Score:  {r2:.4f}")
    print(f"  → Model explains {r2*100:.2f}% of the variance in housing prices")
    print(f"\nRMSE:      ${rmse:,.2f}")
    print(f"  → Average prediction error")
    print()
    
    # Interpretation
    if r2 > 0.9:
        print("🎉 Excellent fit! The model predictions are very accurate.")
    elif r2 > 0.7:
        print("👍 Good fit! The model performs well.")
    elif r2 > 0.5:
        print("⚠️ Moderate fit. The model has reasonable predictive power.")
    else:
        print("👎 Poor fit. No better than guessing the average price.")
    print()
    
    return model, X, y

# Visualize the data points along with the fitted regression line.
def visualize_model(data, model):
    size_col = data.columns[0]
    price_col = data.columns[1]
    
    X = data[[size_col]].values
    y = data[price_col].values
    
    # Generate predictions for the regression line
    y_pred = model.predict(X)
    
    # Create the plot
    plt.figure(figsize=(12, 7))
    
    # Scatter plot of actual data
    plt.scatter(X, y, color='blue', alpha=0.6, s=50, label='Actual Data')
    
    # Regression line
    plt.plot(X, y_pred, color='red', linewidth=2, label='Regression Line')
    
    # Labels and title
    plt.xlabel(size_col, fontsize=12)
    plt.ylabel(price_col, fontsize=12)
    plt.title('Linear Regression: Housing Price Prediction', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Add equation to plot
    equation = f'Price = ${model.coef_[0]:.2f} × Size + ${model.intercept_:,.2f}'
    plt.text(0.05, 0.95, equation, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    print("✅ Opening model visualization (close window to continue)...\n")
    plt.show()

# Get house size input from the user with validation.
# return: float - The validated house size in square feet
def get_user_input():
    while True:
        try:
            size = input("Enter house size in square feet: ").strip()
            
            # Convert to float
            size = float(size)
            
            # Validate the input
            if size <= 0:
                print("❌ Error: House size must be a positive number. Please try again.\n")
                continue
            
            if size > 50000:  # Reasonable upper limit
                print("⚠️ Warning: That's an unusually large house. Please enter a realistic size.\n")
                continue
                
            return size
            
        except ValueError:
            print("❌ Error: Please enter a valid number.\n")
        except KeyboardInterrupt:
            print("\n\n⚠️ Warning: Program interrupted by user.")
            sys.exit(0)

# Predict the price of a house given its size.
def predict_price(model, size):
    # Reshape size to 2D array for sklearn
    size_array = np.array([[size]])
    predicted_price = model.predict(size_array)[0]
    return predicted_price

# Main - run the housing price prediction program.
def main():
    print("\n" + "=" * 60)
    print("  HOUSING PRICE PREDICTION WITH LINEAR REGRESSION")
    print("=" * 60)
    print()
    
    # Step 1: Load the data
    data = load_data('housing_data.csv')
    
    # Step 2: Explore the data
    explore_data(data)
    
    # Step 3: Visualize the data
    input("\nPress Enter to view the data visualization...")
    visualize_data(data)
    
    # Step 4: Train the model
    model, X, y = train_model(data)
    
    # Step 5: Visualize the model fit
    input("Press Enter to view the model visualization...")
    visualize_model(data, model)
    
    # Step 6: Make predictions
    print("=" * 60)
    print("PRICE PREDICTION")
    print("=" * 60)
    print("\nNow you can predict housing prices based on size!")
    print(f"(Training data range: {X.min():.0f} - {X.max():.0f} sqft)\n")
    
    while True:
        # Get user input
        size = get_user_input()
        
        # Make prediction
        predicted_price = predict_price(model, size)
        
        # Display result
        print("\n" + "-" * 60)
        print("PREDICTION RESULT")
        print("-" * 60)
        print(f"House Size:       {size:,.0f} sqft")
        print(f"Predicted Price:  ${predicted_price:,.2f}")
        print("-" * 60)
        
        # Check if input is within training range
        if size < X.min() or size > X.max():
            print("\n⚠️  Note: This size is outside the training data range.")
            print("   Predictions may be less accurate for extrapolation.")
        
        print()
        
        # Ask if user wants to make another prediction
        another = input("\nWould you like to predict another price? (yes/no): ").strip().lower()
        if another not in ['yes', 'y']:
            break
        print()
    
    print("\n" + "=" * 60)
    print("Thank you for using the Housing Price Predictor!")
    print("=" * 60)
    print()


if __name__ == "__main__":
    main()

