import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import os
import time

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# =======================
# PAGE
# =======================

st.set_page_config(
    page_title="English → French",
    layout="wide"
)

st.title(
    "English → French Translator"
)

# =======================
# DATASET
# =======================

FILE = "eng_-french.csv"

if not os.path.exists(FILE):

    st.error(
        "Place eng_-french.csv beside app.py"
    )

    st.stop()

df = pd.read_csv(FILE)

df = df.iloc[:, :2]

df.columns = [
    "English",
    "French"
]

df = df.dropna()

st.success(
    f"{len(df)} rows loaded"
)

# =======================
# PREVIEW
# =======================

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head(20),
    use_container_width=True
)

# =======================
# VISUALIZATION
# =======================

st.subheader(
    "Sentence Length"
)

lengths = []

for s in df["English"]:

    lengths.append(
        len(
            str(s).split()
        )
    )

fig = plt.figure()

plt.hist(
    lengths,
    bins=20
)

st.pyplot(
    fig
)

# =======================
# WORD CHART
# =======================

st.subheader(
    "Top Words"
)

words = []

for s in (
    df[
        "English"
    ]
    .head(5000)
):

    words.extend(
        str(s)
        .lower()
        .split()
    )

freq = (
    pd.Series(
        Counter(
            words
        )
    )
)

freq = (
    freq
    .sort_values(
        ascending=False
    )
    .head(15)
)

st.bar_chart(
    freq
)

# =======================
# MODEL
# =======================

MODEL = (
    "Helsinki-NLP/opus-mt-en-fr"
)

@st.cache_resource
def load_model():

    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            MODEL
        )
    )

    model = (
        AutoModelForSeq2SeqLM
        .from_pretrained(
            MODEL
        )
    )

    return (
        tokenizer,
        model
    )

with st.spinner(
    "Loading model..."
):

    tokenizer, model = (
        load_model()
    )

st.success(
    "Model Ready"
)

# =======================
# INPUT
# =======================

st.subheader(
    "Translate"
)

text = st.text_area(
    "Enter English"
)

# =======================
# PREDICT
# =======================

if st.button(
    "Translate"
):

    if text.strip():

        start = (
            time.time()
        )

        encoded = tokenizer(

            text,

            return_tensors="pt",

            truncation=True

        )

        output = model.generate(

            **encoded,

            max_new_tokens=256

        )

        french = (
            tokenizer.decode(

                output[0],

                skip_special_tokens=True

            )
        )

        elapsed = (
            time.time()
            -
            start
        )

        st.subheader(
            "French"
        )

        st.success(
            french
        )

        st.metric(
            "Time",
            f"{elapsed:.2f}s"
        )

        st.table(

            pd.DataFrame({

                "English":[
                    text
                ],

                "French":[
                    french
                ]

            })

        )

        st.subheader(
            "Input Length"
        )

        st.bar_chart(

            pd.DataFrame({

                "Words":[

                    len(
                        text.split()
                    )

                ]

            })

        )