import plotly.graph_objects as go
import numpy as np
import os

def plot_regression_3d(X, Y, Y_pred, output_dir):
    fig = go.Figure(data=[
        go.Scatter3d(x=X[:, 0], y=X[:, 1], z=Y.flatten(), mode='markers', name='Data Aktual'),
        go.Scatter3d(x=X[:, 0], y=X[:, 1], z=Y_pred.flatten(),
                     mode='markers', name='Prediksi', marker=dict(color='red'))
    ])
    fig.update_layout(title="Regresi Linear (3D)",
                      scene=dict(xaxis_title="X1", yaxis_title="X2", zaxis_title="Y"))

    output_path = os.path.join(output_dir, "regression_plot_3d.html")
    fig.write_html(output_path)
    print(f"Plot 3D tersimpan di {output_path}")
