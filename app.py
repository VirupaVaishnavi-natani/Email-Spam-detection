
import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

st.set_page_config(page_title="Email Spam Detection", page_icon="📨", layout="wide")
DATA_FILE = "spam.csv"

def create_demo_dataset():
    examples = [
        ("ham", "Hey, are we still meeting for lunch today?"),
        ("ham", "Please send me the notes from today's class."),
        ("ham", "I will call you when I reach home."),
        ("ham", "Your appointment is confirmed for tomorrow at 10 am."),
        ("ham", "Can you review the report before the meeting?"),
        ("ham", "Thanks for helping me with the assignment."),
        ("ham", "The train is delayed by fifteen minutes."),
        ("ham", "Don't forget to bring your notebook."),
        ("ham", "Are you free to study together this evening?"),
        ("ham", "Your package has been delivered to the reception."),
        ("ham", "The project presentation starts at 9 am."),
        ("ham", "I have attached the class timetable."),
        ("ham", "Let me know when you are available."),
        ("ham", "Happy birthday! Hope you have a wonderful day."),
        ("ham", "Please confirm whether you received my email."),
        ("ham", "The meeting has been moved to Friday afternoon."),
        ("ham", "I am on my way and should arrive soon."),
        ("ham", "Could you share the document with the team?"),
        ("ham", "Lunch is ready. Come downstairs."),
        ("ham", "Your order is ready for pickup at the store."),
        ("spam", "Congratulations! You have won a free prize. Claim now!"),
        ("spam", "URGENT! You have been selected to receive a cash reward."),
        ("spam", "Win a free phone today. Click this link now."),
        ("spam", "Limited offer! Buy now and get an exclusive discount."),
        ("spam", "You are a lucky winner. Call this number to claim your prize."),
        ("spam", "Earn money fast from home with no experience required."),
        ("spam", "Claim your free gift card before this offer expires."),
        ("spam", "Act now! Your special bonus is waiting for you."),
        ("spam", "Get cheap loans instantly. Apply now."),
        ("spam", "You have won a vacation. Reply to collect your reward."),
        ("spam", "Exclusive deal! Buy one and get three free."),
        ("spam", "Your account has a reward waiting. Click to redeem."),
        ("spam", "Make thousands every week with this simple secret."),
        ("spam", "Final notice: claim your cash prize today."),
        ("spam", "Free entry in our competition. Text WIN to enter."),
        ("spam", "Lowest prices guaranteed. Order today."),
        ("spam", "Congratulations, you qualify for a free luxury gift."),
        ("spam", "Get instant cash. No paperwork needed. Apply today."),
        ("spam", "You have been chosen for a special offer. Respond now."),
        ("spam", "Click here to unlock your exclusive reward."),
    ]
    return pd.DataFrame(examples, columns=["label", "message"])

def load_dataset():
    if not os.path.exists(DATA_FILE):
        df = create_demo_dataset()
        df.to_csv(DATA_FILE, index=False)
        return df, True
    df = pd.read_csv(DATA_FILE)
    if not {"label", "message"}.issubset(df.columns):
        st.error("spam.csv must contain columns named 'label' and 'message'. Using demo data.")
        df = create_demo_dataset()
        df.to_csv(DATA_FILE, index=False)
        return df, True
    df = df[["label", "message"]].dropna()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["label"].isin(["spam", "ham"])]
    df = df[df["message"] != ""]
    return df, False

st.title("📨 Email Spam Detection System")
st.write("Classify a message as **Spam** or **Legitimate (Ham)** using TF-IDF and Multinomial Naive Bayes.")

df, is_demo = load_dataset()

if is_demo:
    st.warning("A small demonstration dataset was created automatically. It is only for testing; its metrics are not reliable for real-world use. Use a larger labeled dataset for meaningful evaluation.")

counts = df["label"].value_counts()

if len(df) < 10 or df["label"].nunique() < 2 or counts.min() < 2:
    st.error("The dataset needs at least 10 messages and at least 2 examples of each class (spam and ham).")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.25,
    random_state=42,
    stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
    ("classifier", MultinomialNB()),
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="spam", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="spam", zero_division=0)

tab_predict, tab_metrics, tab_data = st.tabs([
    "🔎 Check a Message",
    "📊 Model Evaluation",
    "📁 Dataset"
])

with tab_predict:
    st.subheader("Test a message")

    message = st.text_area(
        "Paste an email or SMS message",
        placeholder="Example: Congratulations! You have won a free prize. Claim now!",
        height=150
    )

    if st.button("Check message", type="primary"):
        if not message.strip():
            st.error("Please enter a message first.")
        else:
            prediction = model.predict([message])[0]
            probabilities = model.predict_proba([message])[0]
            classes = list(model.named_steps["classifier"].classes_)
            spam_probability = float(probabilities[classes.index("spam")])

            if prediction == "spam":
                st.error("🚨 Prediction: SPAM")
            else:
                st.success("✅ Prediction: LEGITIMATE (HAM)")

            st.metric("Model's estimated spam probability", f"{spam_probability:.1%}")
            st.caption("This probability is the model's estimate, not a guarantee that the message is spam or safe.")

with tab_metrics:
    st.subheader("Evaluation on held-out test data")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy:.1%}")
    c2.metric("Spam precision", f"{precision:.1%}")
    c3.metric("Spam recall", f"{recall:.1%}")
    c4.metric("Spam F1-score", f"{f1:.1%}")

    st.write("**Confusion matrix**")

    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

    # Only change: reduce the confusion matrix size
    fig, ax = plt.subplots(figsize=(4, 3))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted ham", "Predicted spam"],
        yticklabels=["Actual ham", "Actual spam"],
        annot_kws={"size": 10},
        cbar=False,
        ax=ax
    )

    ax.set_xlabel("Prediction")
    ax.set_ylabel("Actual label")

    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    st.write("**Classification report**")

    report = classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        zero_division=0,
        output_dict=True
    )

    st.dataframe(
        pd.DataFrame(report).transpose().round(3),
        use_container_width=True
    )

    st.caption("Accuracy is the overall share of correct predictions. Precision tells how many messages predicted as spam were actually spam in the labeled test data. Recall tells how many actual spam messages were detected. F1 balances precision and recall.")

with tab_data:
    st.subheader("Dataset summary")

    left, right = st.columns(2)

    with left:
        st.metric("Total messages", len(df))
        st.write("Label counts")
        st.bar_chart(df["label"].value_counts())

    with right:
        st.write("Sample records")
        st.dataframe(df.head(20), use_container_width=True)

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download dataset CSV",
        data=csv_data,
        file_name="spam.csv",
        mime="text/csv"
    )

st.divider()

st.caption("Built with Python, Pandas, Scikit-learn, TF-IDF, Multinomial Naive Bayes, Matplotlib, Seaborn, and Streamlit.")