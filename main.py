import numpy as np
import pandas as pd
from data_handler import load_data, preprocess_data, split_data
from model import create_model, train_model, evaluate_model

def generate_sample_data(num_samples=1000, num_features=10, num_classes=2):
    """Generate sample data for demonstration."""
    np.random.seed(42)
    features = np.random.randn(num_samples, num_features)
    labels = np.random.randint(0, num_classes, num_samples)
    data = pd.DataFrame(features, columns=[f'feature_{i}' for i in range(num_features)])
    data['label'] = labels
    return data

if __name__ == "__main__":
    # Generate sample data (replace with actual data file)
    data = generate_sample_data()
    data.to_csv('../data/sample_data.csv', index=False)
    
    # Load and preprocess data
    features, labels, label_encoder, scaler = preprocess_data(data)
    X_train, X_test, y_train, y_test = split_data(features, labels)
    
    # Create and train model
    input_dim = features.shape[1]
    num_classes = len(np.unique(labels))
    model = create_model(input_dim, num_classes)
    model = train_model(model, X_train, y_train)
    
    # Evaluate model
    loss, accuracy = evaluate_model(model, X_test, y_test)
    print(f"Test Loss: {loss}, Test Accuracy: {accuracy}")
    
    # Save model
    model.save('../models/intrusion_model.h5')
    print("Model saved to ../models/intrusion_model.h5")