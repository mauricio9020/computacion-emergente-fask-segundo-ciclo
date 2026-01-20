from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import os
from io import StringIO
from utils import data_processor

app = Flask(__name__)
app.secret_key = 'supersecretkey'  # In production, use a secure key

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        session['username'] = request.form.get('username')
        return redirect(url_for('upload'))
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'username' not in session:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        data_input = request.form.get('manual_data')
        file = request.files.get('file_data')
        
        df = None
        try:
            if file and file.filename != '':
                df = pd.read_csv(file)
            elif data_input:
                # Expecting CSV format in text area
                df = pd.read_csv(StringIO(data_input))
            
            if df is not None:
                # Save dataframe to json for session (simplify for demo, might be large)
                # For small datasets this is fine. For large, save to file.
                session['data'] = df.to_json()
                session['columns'] = list(df.columns)
                return redirect(url_for('select_model'))
            else:
                return render_template('upload.html', error="Por favor ingresa datos o sube un archivo.")
        except Exception as e:
            return render_template('upload.html', error=f"Error al procesar datos: {e}")

    return render_template('upload.html', name=session['username'])

@app.route('/select_model')
def select_model():
    if 'data' not in session:
        return redirect(url_for('upload'))
    return render_template('select.html', columns=session.get('columns'))

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'data' not in session:
        return redirect(url_for('upload'))
    
    model_type = request.form.get('model_type')
    df = pd.read_json(session['data'])
    
    result = None
    plot_url = None
    
    try:
        if model_type == 'kmeans':
            k = int(request.form.get('k_clusters', 3))
            result, plot_url = data_processor.perform_kmeans(df, k)
        elif model_type == 'decision_tree':
            target_col = request.form.get('target_col')
            if not target_col:
                # Default to last column if not specified
                target_col = df.columns[-1]
            result, plot_url = data_processor.perform_decision_tree(df, target_col)
        elif model_type == 'regression':
            x_col = request.form.get('x_col')
            y_col = request.form.get('y_col')
            if not x_col or not y_col:
                raise ValueError("Debes seleccionar ambas variables para la regresión.")
            result, plot_url = data_processor.perform_regression(df, x_col, y_col)
            
        return render_template('results.html', result=result, plot_url=plot_url, model_type=model_type)
    except Exception as e:
        return render_template('select.html', columns=session.get('columns'), error=f"Error en análisis: {e}")

if __name__ == '__main__':
    # host='0.0.0.0' permite acceso desde otras PCs/Celulares en la misma red
    app.run(debug=True, host='0.0.0.0')
