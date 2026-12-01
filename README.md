# Sentiment Analysis Using LSTM

This project uses the IMDB movie-review dataset provided by `tf.keras.datasets.imdb`. The first training run downloads the dataset. No manual dataset folder is needed. The dataset contains labelled positive/negative reviews; this model uses a 10,000-word vocabulary and pads sequences to 200 tokens.

## Setup (Anaconda Prompt)
```bash
conda create -n sentimentdl python=3.10 -y
conda activate sentimentdl
cd Desktop\Sentiment_Analysis_LSTM
pip install -r requirements.txt
```
## Run
```bash
python train.py
python evaluate.py
streamlit run app.py
```
Open `http://localhost:8501`. Enter an English movie review and click Analyze sentiment. The output is Positive/Negative and a positive sentiment score. Stop with CTRL+C.
