from pathlib import Path
import json, tensorflow as tf, matplotlib.pyplot as plt
VOCAB=10000; MAXLEN=200; EPOCHS=5
def main():
    Path("models").mkdir(exist_ok=True); Path("outputs").mkdir(exist_ok=True)
    print("Loading IMDB movie-review dataset from Keras (first run may download it).")
    (x_train,y_train),(x_test,y_test)=tf.keras.datasets.imdb.load_data(num_words=VOCAB)
    x_train=tf.keras.preprocessing.sequence.pad_sequences(x_train,maxlen=MAXLEN)
    x_test=tf.keras.preprocessing.sequence.pad_sequences(x_test,maxlen=MAXLEN)
    x_tr,x_val=x_train[5000:],x_train[:5000]; y_tr,y_val=y_train[5000:],y_train[:5000]
    model=tf.keras.Sequential([
      tf.keras.layers.Embedding(VOCAB,64,input_length=MAXLEN),
      tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64,dropout=.2,recurrent_dropout=0)),
      tf.keras.layers.Dense(64,activation="relu"),
      tf.keras.layers.Dropout(.4),
      tf.keras.layers.Dense(1,activation="sigmoid")])
    model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
    cb=[tf.keras.callbacks.EarlyStopping(patience=2,restore_best_weights=True,monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint("models/sentiment_lstm.keras",save_best_only=True,monitor="val_loss")]
    hist=model.fit(x_tr,y_tr,validation_data=(x_val,y_val),epochs=EPOCHS,batch_size=128,callbacks=cb)
    model.save("models/sentiment_lstm.keras")
    word_index=tf.keras.datasets.imdb.get_word_index()
    with open("models/word_index.json","w") as f: json.dump(word_index,f)
    plt.figure(); plt.plot(hist.history["accuracy"],label="train"); plt.plot(hist.history["val_accuracy"],label="validation")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.tight_layout(); plt.savefig("outputs/training_accuracy.png"); plt.close()
if __name__=="__main__": main()
