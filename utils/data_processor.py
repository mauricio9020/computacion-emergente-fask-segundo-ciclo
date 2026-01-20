import pandas as pd
import matplotlib.pyplot as plt
import io
import base64
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

def create_plot_url(plt):
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return 'data:image/png;base64,{}'.format(plot_url)

def perform_kmeans(df, k=3):
    # Select only numeric columns for K-Means
    numeric_df = df.select_dtypes(include=['number'])
    if numeric_df.empty:
        raise ValueError("No hay columnas numéricas para K-Means")
    
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(numeric_df)
    
    # Plotting (Scatter plot of first 2 dimensions if available)
    plt.figure(figsize=(8, 6))
    if numeric_df.shape[1] >= 2:
        plt.scatter(numeric_df.iloc[:, 0], numeric_df.iloc[:, 1], c=labels, cmap='viridis')
        plt.xlabel(numeric_df.columns[0])
        plt.ylabel(numeric_df.columns[1])
        plt.title(f'K-Means Clustering (K={k})')
    else:
        plt.hist(numeric_df.iloc[:, 0], bins=20)
        plt.title('Histograma de datos (1D)')
    
    plot_url = create_plot_url(plt)
    
    return f"Se han agrupado los datos en {k} clusters.", plot_url

def perform_decision_tree(df, target_col):
    # Prepare data
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Encode categorical variables if any
    le = LabelEncoder()
    # Encode target if categorical
    if y.dtype == 'object':
        y = le.fit_transform(y)
        
    # Encode features
    X_encoded = X.copy()
    for col in X_encoded.select_dtypes(include=['object']).columns:
        X_encoded[col] = le.fit_transform(X_encoded[col])
        
    # Split (just for training verification, but we use full for visualization)
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X_train, y_train)
    
    score = clf.score(X_test, y_test)
    
    plt.figure(figsize=(12, 8))
    plot_tree(clf, feature_names=X.columns, filled=True)
    plt.title(f'Árbol de Decisión (Accuracy: {score:.2f})')
    
    plot_url = create_plot_url(plt)
    
    return f"Árbol de Decisión generado con una precisión estimada de {score:.2f}", plot_url

def perform_regression(df, x_col, y_col):
    # Check if columns are numeric
    if not pd.api.types.is_numeric_dtype(df[x_col]) or not pd.api.types.is_numeric_dtype(df[y_col]):
        raise ValueError("Ambas columnas deben ser numéricas para la Regresión Simple")

    X = df[[x_col]].values
    y = df[y_col].values
    
    # Simple linear regression
    reg = LinearRegression()
    reg.fit(X, y)
    
    y_pred = reg.predict(X)
    r2 = r2_score(y, y_pred)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color='blue', label='Datos')
    plt.plot(X, y_pred, color='red', linewidth=2, label='Línea de Tendencia')
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f'Regresión Lineal: {x_col} vs {y_col}')
    plt.legend()
    
    plot_url = create_plot_url(plt)
    
    return f"Regresión completada. Coeficiente: {reg.coef_[0]:.4f}, Intercepto: {reg.intercept_:.4f}, R²: {r2:.4f}", plot_url
