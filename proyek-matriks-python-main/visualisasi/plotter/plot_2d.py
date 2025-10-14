import plotly.graph_objects as go
import os

def plot_regression_2d(X, Y, Y_pred, output_dir):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=X.flatten(), y=Y.flatten(), mode='markers', name='Data Aktual'))
    fig.add_trace(go.Scatter(x=X.flatten(), y=Y_pred.flatten(), mode='lines', name='Regresi', line=dict(color='red')))
    fig.update_layout(title="Regresi Linear (2D)", xaxis_title="X", yaxis_title="Y")

    output_path = os.path.join(output_dir, "regression_plot_2d.html")
    fig.write_html(output_path)
    print(f"Plot 2D tersimpan di {output_path}")
