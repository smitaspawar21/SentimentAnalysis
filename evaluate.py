import tensorflow as tf
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay,accuracy_score
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
def main():
    (_, _),(x,y)=tf.keras.datasets.imdb.load_data(num_words=10000)
    x=tf.keras.preprocessing.sequence.pad_sequences(x,maxlen=200)
    m=tf.keras.models.load_model("models/sentiment_lstm.keras")
    p=m.predict(x,batch_size=256,verbose=1).ravel(); pred=(p>=.5).astype(int)
    print("Accuracy:",accuracy_score(y,pred))
    print(classification_report(y,pred,target_names=["Negative","Positive"],zero_division=0))
    Path("outputs").mkdir(exist_ok=True)
    ConfusionMatrixDisplay(confusion_matrix(y,pred),display_labels=["Negative","Positive"]).plot(cmap="Blues")
    plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png"); plt.close()
if __name__=="__main__": main()
