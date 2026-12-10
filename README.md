# Email Spam Detection System

A beginner-friendly Data Science and Natural Language Processing (NLP) project that classifies text messages as **Spam** or **Legitimate (Ham)** using TF-IDF and the Multinomial Naive Bayes machine learning algorithm.

## Features

- Classifies email or SMS text as spam or legitimate (ham).
- Converts text into numerical features using TF-IDF.
- Uses a Multinomial Naive Bayes classifier.
- Displays accuracy, spam precision, spam recall, and F1-score.
- Visualizes model performance using a confusion matrix.
- Displays a classification report.
- Shows dataset statistics and sample records.
- Allows users to download the dataset as a CSV file.
- Automatically creates a small demonstration dataset if `spam.csv` is missing.
- Provides an interactive web interface using Streamlit.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Matplotlib
- Seaborn
- Streamlit

## Run on Windows

### 1. Install Python

Install Python 3.11 or 3.12 from the official website:

https://www.python.org/downloads/

During installation, select **Add Python to PATH**.

### 2. Clone the Repository

Open Command Prompt and run:

```bat
git clone https://github.com/VirupaVaishnavi-natani/Email-Spam-detection.git
```

### 3. Open the Project Folder

```bat
cd Email-Spam-detection
```

### 4. Create and Activate a Virtual Environment

Creating a virtual environment is recommended.

```bat
python -m venv .venv
.venv\Scripts\activate
```

### 5. Install Dependencies

```bat
python -m pip install -r requirements.txt
```

### 6. Run the Application

```bat
python -m streamlit run app.py
```

### 7. Open the Application

Open the local URL displayed in Command Prompt. It is usually:

http://localhost:8501

## How It Works

1. **Dataset loading:** Loads labeled messages from `spam.csv`.
2. **Data cleaning:** Removes missing values, empty messages, and invalid labels.
3. **Text vectorization:** Uses TF-IDF to convert text into numerical features.
4. **Model training:** Trains a Multinomial Naive Bayes classifier using the training dataset.
5. **Message prediction:** Predicts whether a user-provided message is spam or legitimate.
6. **Model evaluation:** Calculates evaluation metrics on a held-out test dataset.
7. **Visualization:** Displays a confusion matrix, classification report, and dataset summary.

## Dataset

The application expects a CSV file named `spam.csv` with the following columns:

| Column | Description |
|---|---|
| `label` | Message category: `spam` or `ham` |
| `message` | Text of the email or SMS message |

Example:

```csv
label,message
ham,"Are we still meeting today?"
spam,"Congratulations, claim your free prize now!"
```

If the file is missing, the application automatically creates a small illustrative dataset containing sample spam and legitimate messages.

**Important:** The built-in demonstration dataset is intended only to show how the application works. Its evaluation metrics are not representative of real-world performance. For meaningful evaluation, use a larger, labeled, appropriately licensed dataset.

## Model Evaluation

The application displays the following metrics:

- **Accuracy:** The proportion of all test messages classified correctly.
- **Spam Precision:** The proportion of messages predicted as spam that are actually spam.
- **Spam Recall:** The proportion of actual spam messages correctly detected.
- **F1-score:** A combined measure of spam precision and spam recall.
- **Confusion Matrix:** Shows correct and incorrect predictions for spam and ham.
- **Classification Report:** Summarizes precision, recall, F1-score, and support for each class.

The reported results depend on the dataset and train-test split.

## Project Structure

```text
Email-Spam-detection/
├── app.py
├── requirements.txt
├── README.md
└── spam.csv
```

The `spam.csv` file may be generated automatically when the application runs for the first time if it does not already exist.

## Privacy Notice

Use public or appropriately licensed datasets for testing. Do not include private emails or personal information without permission.

## Disclaimer

This project is intended for educational and demonstration purposes. Its predictions are not guaranteed to be correct, and the application should not be treated as a complete email security system.
