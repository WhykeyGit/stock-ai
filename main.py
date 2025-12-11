
import config
from stock_data import StockData
import model_util as mu
import randforest as rf

def main():

    # Download stock data
    sd = StockData()
    sd.download()
    features = mu.prepare_features_for_rf(sd.data, 'NVDA')
    model, metrics = rf.train_random_forest(features)
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}")
    print(f"\nClassification Report:")
    for class_label in ['0', '1']:
        print(f"Class {class_label}:")
        print(f"  Precision: {metrics['report'][class_label]['precision']:.2%}")
        print(f"  Recall: {metrics['report'][class_label]['recall']:.2%}")
        print(f"  F1-Score: {metrics['report'][class_label]['f1-score']:.2%}")

if __name__ == "__main__":
    main()