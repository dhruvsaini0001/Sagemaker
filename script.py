
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix,precision_score,accuracy_score
import sklearn
import joblib
import boto3
import pathlib  
from io import StringIO
import argparse
import os
import pandas as pd
import numpy as np  


def model_fn(model_dir):
    """Deserialize and return fitted model.
    Note that this should have the same name as the serialized model
    in the main if statement.
    """
    clf = joblib.load(os.path.join(model_dir, "model.joblib"))
    return clf

if __name__ == "__main__":

    print("[INFO] Extracting the arguments")
    parser = argparse.ArgumentParser()

    ## hyperparameters sent by sagemaker training job
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--random_state', type=int, default=0)

    ## data, model, and output directories
    parser.add_argument('--model_dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--test', type=str, default=os.environ.get('SM_CHANNEL_TEST'))
    parser.add_argument('--train-file', type=str, default='train-v-1.csv')
    parser.add_argument('--test-file', type=str, default='test-v-1.csv')

    args, _ = parser.parse_known_args()

    print("Sklearn version:", sklearn.__version__)
    print("joblib version:", joblib.__version__)

    print("[INFO] Reading the training data")
    print()
    train_df =  pd.read_csv(os.path.join(args.train, args.train_file))
    test_df =  pd.read_csv(os.path.join(args.test, args.test_file))

    features = list(train_df.columns)
    label   = features.pop(-1)  

    print("[INFO] building training and testing datasets")
    print()
    X_train = train_df[features]
    y_train = train_df[label]
    X_test = test_df[features]
    y_test = test_df[label]

    print("columns names:")
    print(features  )
    print()

    print("label name:")
    print(label)    
    print( )

    print("shape of data:")
    print()

    print("shape of training data (85%)")
    print(X_train.shape)
    print(y_train.shape)
    print()

    print("shape of testing data (15%)")
    print(X_test.shape) 
    print(y_test.shape)
    print()

    print("training randomforest model....")
    print()
    model= RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.random_state,verbose=2,n_jobs=1)


    model.fit(X_train, y_train)
    print()

    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump(model, model_path)
    print("model saved at : ", model_path)

    y_pred_test = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    print("Test Accuracy: {:.2f}%".format(test_accuracy * 100))
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred_test))
    print()
